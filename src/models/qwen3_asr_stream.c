/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_stream.c
 * @brief  Live Qwen3-ASR (moltra.h pn_asr_stream_*): the reference streaming re-feed (qwen_asr streaming_transcribe)
 *         and a wake mode for an armed microphone.
 * @status Done.
 * @issues None
 * @todo   None
 *
 * The stream keeps the audio at the rate it was opened with and resamples what it decodes, the whole range each
 * time, so a push's size never changes the samples. Dictation, as the reference: audio is consumed in whole chunks
 * of interval_s; each chunk appends to the decoded audio and re-feeds ALL of it, with the prompt plus a prefix:
 * nothing for the first 2 chunks, then the previous raw output's tokens minus the last 5 (more while the decoded
 * prefix is not whole UTF-8). The raw output is prefix + generated text; the transcript is its parse. A tail
 * shorter than a chunk waits. The finish (PN_ASR_FINISH) is by default exact: the offline text (pn_asr_transcribe's:
 * peak normalised, split past the longest pass) through pn_asr_finish, the cache's rows reused and the live raw text
 * checked as a draft in batched passes, so only the tail and the misses cost steps; its live passes check their
 * prefix, and a greedy last pass with a quiet tail is the finish. live: the live text, the last pass's when the
 * audio after it is quiet, else one more pass over all the audio with the next prefix (the streaming WER, not the
 * offline one). offline: the plain offline decode.
 * A dictation resamples through one pn_resampler: each pass computes only the 16 kHz samples new audio changes.
 * A dictation skips the pass of a chunk when everything after the last pass is quiet and that pass ended on at least
 * QUIET_PASS_S of quiet (the live text would not change), so the end of speech never waits on a pass over silence.
 * With the exact finish and a quiet end the finish is the offline text of the audio to the last pass (the quiet
 * left out), made in that skipped pass's time when the last pass was not already the plain decode.
 * The reference feeds streaming audio as given, so the re-decodes do not normalise. A dictation's re-decodes share a
 * cache (qwen3_asr_cache.h): each recomputes only the mel frames, encoder windows and decoder rows the new audio
 * changes, with the same result.
 * Segments (PN_ASR_SEGMENTS: the least seconds of a segment; 0 = off; unset: SEG_MIN_S where the KV lives on a die,
 * else off): a dictation's passes stop re-reading everything once there is a pause. When the last pass ended on
 * SEG_PAUSE_S of quiet, or a pause lies in the new audio (then this pass ends SEG_PAUSE_S into it), the live
 * segment's text is final; the next segment starts in that pause and its passes read only its own audio, on a
 * second state and cache, with the prefix rule counted from its first chunk. The transcript is the ended segments'
 * texts joined (a space between ASCII words), then the live one's. The finish does not change: the first state
 * and cache hold the whole audio's prompt rows, filled one closed encoder window at a time (pn_asr_prime), and the
 * exact finish decodes all the audio from them with the segments' raw texts joined as its draft.
 * Wake: every interval_s of new audio one re-decode of the last window_s seconds from its last pause (WAKE_PAUSE_S of
 * quiet, the 100 ms measure the split uses; or the session's start, where listening began), no prefix; older audio is
 * dropped. A window with no such start (speech runs across its start: its first word is a fragment) or no sound after
 * it is not decoded, and the text is cleared: the wake word must follow a pause, and a cut word or silence never reads
 * as it. A wake pass writes at most WAKE_MAX_TOKENS (the wake word is in the first words). A dictate starts no
 * earlier than the last wake pass's start, so no speech before the wake word joins it.
 * pn_asr_stream_append + pn_asr_stream_update split a push for a caller that decodes off the push (the serve's
 * background sessions): append only buffers; update runs at most one re-decode, to the latest whole chunk, so a
 * decode that fell behind catches up in one pass (the chunks it skipped still count for the prefix rule).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../include/moltra.h"
#include "../audio/resample.h"
#include "../core/bpe_specials.h"
#include "../core/engine.h"
#include "../core/pn_log.h"
#include "llama.h"
#include "qwen3_asr_cache.h"
#include "qwen3_asr_load.h"
#include "qwen3_asr_parse.h"
#include "qwen3_asr_pass.h"

#define UNFIXED_CHUNKS 2   /* the reference unfixed_chunk_num */
#define UNFIXED_TOKENS 5   /* the reference unfixed_token_num */
#define ASR_RATE 16000
#define QUIET_PASS_S 0.3   /* a dictation skips a pass over quiet audio once the last pass ended on this much quiet */
#define WAKE_PAUSE_S 0.3   /* wake: a pass starts after this much quiet (keeping 0.1 s of it before the sound) */
#define WAKE_MAX_TOKENS 12 /* wake: tokens a pass writes (the language header, then the first words) */
#define SEG_MIN_S 2.0      /* segments: the default least length before a pause ends one (PN_ASR_SEGMENTS) */
#define SEG_PAUSE_S 0.3    /* segments: a segment ends where its last pass ended on this much quiet */
#define SEG_BACK_S 0.1     /* segments: the next one starts at least this far back into that quiet */
#define SEG_LEAD_S 0.2     /* segments: ... and no earlier than this before its first sound */

static double trailing_silence(const pn_asr_stream *s);
static double quiet_before(const pn_asr_stream *s, size_t end);
static int exact_from_live(const pn_asr_stream *s);
static int exact_finish(pn_asr_stream *s, size_t end, pn_asr_result *out);

struct pn_asr_stream {
    pn_model *model;
    pn_state *state;
    pn_asr_opts opts;
    char *language, *context;
    int rate, mode;
    size_t chunk, window;     /* in samples at rate */
    size_t max_keep;          /* dictation samples the longest pass holds */
    float *aud;               /* kept audio: from the dictation start, or the wake window */
    size_t n, cap;
    size_t base;              /* absolute sample index of aud[0] */
    size_t done;              /* dictation: samples already consumed into whole chunks; wake: since the update */
    size_t decoded_end;       /* absolute sample index where the last re-decode's audio ends */
    int chunk_id;
    char *raw, *text;
    size_t stable;
    int updates;
    double decode_ms;
    pn_asr_cache *cache;      /* dictation: what the last re-decode computed (qwen3_asr_cache.h) */
    int *ids, n_ids;          /* the last re-decode's raw text as token ids (the finish's draft) */
    int greedy;               /* the last re-decode wrote what the plain decode of its audio writes */
    pn_resampler *rs;         /* dictation: the audio at 16 kHz so far (each pass resamples only the new samples) */
    pn_asr_result pre;        /* the exact finish: the finish of aud[0, pre_end), made during the quiet after it */
    size_t pre_end;           /* 0 = none */
    size_t wake_from;         /* wake: absolute sample where the last wake pass started */
    /* Segments (dictation, seg_min_s > 0): once a pass ends on a pause, later passes read only the audio from that
     * pause on (seg_at), on seg_state / seg_cache; state / cache keep the whole audio's prompt rows for the finish
     * (pn_asr_prime, one whole encoder window at a time). */
    double seg_min_s;         /* 0: off */
    size_t seg_at;            /* sample in aud where the live segment starts */
    int segs, seg_chunk0;     /* segments ended; chunk_id when the live one began */
    pn_state *seg_state;      /* the live segment's state (this stream's own) */
    pn_asr_cache *seg_cache;
    char *seg_text;           /* the live segment's transcript (text is done_text + it) */
    char *done_text, *done_raw; /* the ended segments' transcript; their raw text (the finish's draft) */
    int primed;               /* whole encoder windows of the audio in state / cache */
    size_t ended_at;          /* where the last ended segment's audio ends */
};

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e3 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

static char *dup_or_null(const char *s)
{
    return s && s[0] ? strdup(s) : NULL;
}

/* Bytes are whole UTF-8 (the reference keeps backing off while its decode shows U+FFFD). */
static int utf8_whole(const unsigned char *s, size_t n)
{
    for (size_t i = 0; i < n;) {
        unsigned c = s[i];
        size_t k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (k == 0 || i + k > n)
            return 0;
        for (size_t j = 1; j < k; j++)
            if ((s[i + j] & 0xc0) != 0x80)
                return 0;
        i += k;
    }
    return 1;
}

/* The decode of ids[0, end). New string, or NULL. */
static char *decode_ids(pn_model *m, const int *ids, int end)
{
    size_t len = 0, cap = 64;
    char *s = malloc(cap);
    for (int i = 0; s && i < end; i++) {
        char *p = pn_asr_token_bytes(m->tokenizer, ids[i]);
        size_t k = p ? strlen(p) : 0;
        if (len + k + 1 > cap) {
            char *g = realloc(s, (cap = (len + k + 1) * 2));
            if (!g) {
                free(p);
                free(s);
                return NULL;
            }
            s = g;
        }
        memcpy(s + len, p ? p : "", k);
        len += k;
        free(p);
    }
    if (s)
        s[len] = 0;
    return s;
}

/* "" for the first UNFIXED_CHUNKS, else raw's tokens minus the last UNFIXED_TOKENS, backing off one more while the
 * decode is not whole UTF-8 (qwen3_asr_pass.h). */
char *pn_asr_rollback_prefix(pn_model *model, const char *raw, int chunk_id)
{
    if (chunk_id < UNFIXED_CHUNKS || !raw || !raw[0])
        return strdup("");
    int n = 0;
    int *ids = pn_asr_text_ids(model, raw, &n);
    if (!ids)
        return n == 0 ? strdup("") : NULL;
    char *p = NULL;
    for (int k = UNFIXED_TOKENS;; k++) {
        int end = n - k > 0 ? n - k : 0;
        free(p);
        p = end > 0 ? decode_ids(model, ids, end) : strdup("");
        if (!p || end == 0 || utf8_whole((const unsigned char *)p, strlen(p)))
            break;
    }
    free(ids);
    return p;
}

/* The prefix the next chunk is fed. New string, or NULL. */
static char *next_prefix(pn_asr_stream *s)
{
    return pn_asr_rollback_prefix(s->model, s->raw, s->chunk_id - s->seg_chunk0);   /* the live segment's chunks */
}

/* a, then b, a space between them when a ends and b starts on a non-space ASCII byte (other scripts: none, as the
 * offline split joins its pieces). New string, or NULL. */
static char *join_text(const char *a, const char *b)
{
    size_t na = a ? strlen(a) : 0, nb = b ? strlen(b) : 0;
    int sp = na && nb && (unsigned char)a[na - 1] < 0x80 && (unsigned char)b[0] < 0x80 && a[na - 1] != ' ' &&
             b[0] != ' ' && a[na - 1] != '\n' && b[0] != '\n';
    char *s = malloc(na + (size_t)sp + nb + 1);
    if (s) {
        memcpy(s, a ? a : "", na);
        if (sp)
            s[na] = ' ';
        memcpy(s + na + (size_t)sp, b ? b : "", nb + 1);
    }
    return s;
}

/* The transcript: the ended segments' text, then the live one's. 0, or -1. */
static int compose_text(pn_asr_stream *s)
{
    char *t = s->segs > 0 ? join_text(s->done_text, s->seg_text) : strdup(s->seg_text ? s->seg_text : "");
    if (!t)
        return -1;
    free(s->text);
    s->text = t;
    return 0;
}

/* stable: the visible part of the next prefix (as the transcript shows it: parsed, or raw with no_repetition_fix),
 * when the live segment's transcript starts with it, after the ended segments' text. */
static void set_stable(pn_asr_stream *s)
{
    char *p = next_prefix(s);
    const char *seg = s->seg_text;
    size_t off = s->text && seg ? strlen(s->text) - strlen(seg) : 0;   /* the live segment's text is text's tail */
    s->stable = s->segs > 0 ? off : 0;   /* the ended segments' text no longer changes */
    if (p && p[0] && seg) {
        char lang[32];
        int no_speech = 0;
        char *v = s->opts.no_repetition_fix ? strdup(p)
                                            : pn_asr_parse_output(p, s->language, lang, sizeof lang, &no_speech);
        size_t k = v ? strlen(v) : 0;
        if (v && k <= strlen(seg) && memcmp(v, seg, k) == 0)
            s->stable = off + k;
        free(v);
    }
    free(p);
}

/* How a dictation finishes (PN_ASR_FINISH, the file comment): exact (unset), live or offline. */
enum { FINISH_LIVE, FINISH_EXACT, FINISH_OFFLINE };

static int finish_mode(void)
{
    const char *how = getenv("PN_ASR_FINISH");
    if (how && strcmp(how, "live") == 0)
        return FINISH_LIVE;
    return how && strcmp(how, "offline") == 0 ? FINISH_OFFLINE : FINISH_EXACT;
}

double pn_asr_segment_min_s(const pn_model *model)
{
    const char *v = getenv("PN_ASR_SEGMENTS");
    if (!v || !v[0])   /* default: on where the KV lives on a die (a second state's host ring is lazy pages) */
        return model && model->config.host_kv_lazy ? SEG_MIN_S : 0;
    double s = atof(v);
    return s > 0 ? s : 0;
}

/* Segments: the whole audio's prompt rows in state / cache (the finish's), up to the last whole encoder window
 * that the 16 kHz samples y[0, m) reach past with a second to spare (the resampler's last samples still move). */
static void prime(pn_asr_stream *s, const float *y, size_t m)
{
    const pn_qwen3_asr_model *a = s->model->asr;
    const pn_asr_hparams *hp = &a->hp;
    size_t win = (size_t)hp->window_frames * (size_t)hp->hop, pad = (size_t)hp->n_fft / 2;
    if (!y || win == 0 || m < ASR_RATE + pad)
        return;
    int k = (int)((m - ASR_RATE - pad) / win);
#if defined(PN_ASR_SEG_RED) && PN_ASR_SEG_RED == 2   /* red: nothing primed */
    k = 0;
#endif
    if (k > s->primed && pn_asr_prime(s->model, s->state, y, (size_t)k * win + pad, &s->opts, s->cache, k) == 0)
        s->primed = k;
}

/* raw's transcript part: after its <asr_text> tag (the language header before it), or all of it. */
static const char *raw_text_part(const char *raw)
{
    const char *t = raw ? strstr(raw, "<asr_text>") : NULL;
    return t ? t + strlen("<asr_text>") : raw ? raw : "";
}

/* Segments: the live segment ended where its last pass did (end), on a pause, so its text is final. The next one
 * starts in that pause: SEG_BACK_S back from end, or later, SEG_LEAD_S before the first sound after end, and at
 * least 0.5 s before pass_end (the next pass's end). 0, or -1 (segments stay off for this dictation). */
static int seg_end(pn_asr_stream *s, size_t end, size_t pass_end)
{
    if (!s->seg_state) {
        s->seg_state = pn_state_new(s->model);
        s->seg_cache = pn_asr_cache_new();
    } else {
        pn_asr_cache_clear(s->seg_cache);
    }
    char *t = s->seg_state && s->seg_cache ? join_text(s->done_text, s->seg_text) : NULL;
    char *r = t ? (s->segs == 0 ? strdup(s->raw) : join_text(s->done_raw, raw_text_part(s->raw))) : NULL;
    if (!r) {
        free(t);
        s->seg_min_s = 0;
        return -1;
    }
    free(s->done_text);
    free(s->done_raw);
    s->done_text = t;
    s->done_raw = r;
    s->segs++;
    s->ended_at = end;
    size_t back = (size_t)(SEG_BACK_S * s->rate), lead = (size_t)(SEG_LEAD_S * s->rate), win = (size_t)(s->rate / 10);
    size_t lo = end > back ? end - back : 0, at = lo, nw = win ? s->n / win : 0;
    double loudest = 0;
    for (size_t w = 0; w < nw; w++) {   /* the quiet measure of trailing_silence, forward from end */
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[w * win + i]);
        loudest = sum / win > loudest ? sum / win : loudest;
    }
    double floor = loudest * 0.1 > 1e-3 ? loudest * 0.1 : 1e-3;
    for (size_t w = win ? end / win + 1 : nw; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[w * win + i]);
        if (sum / win >= floor) {
            size_t from = w * win > lead ? w * win - lead : 0;
            at = from > at ? from : at;
            break;
        }
    }
    size_t last = pass_end > (size_t)(s->rate / 2) ? pass_end - (size_t)(s->rate / 2) : 0;
    s->seg_at = at <= last ? at : last > lo ? last : lo;
    s->seg_chunk0 = s->chunk_id;
    free(s->raw);
    s->raw = NULL;
    s->n_ids = 0;
    s->greedy = 0;
    free(s->seg_text);
    s->seg_text = strdup("");
    if (getenv("PN_ASR_TRACE"))
        pn_logf("qwen3-asr stream: segment %d ended at %.2f s; the next from %.2f s\n", s->segs,
                (double)(s->base + end) / s->rate, (double)(s->base + s->seg_at) / s->rate);
    return s->seg_text ? 0 : -1;
}

/* Segments: where a pause in the audio after the last pass's end (end) ends the live segment: SEG_PAUSE_S into a
 * run of quiet 100 ms windows (the trailing_silence measure, windows from the dictation start) that sound follows
 * before pass_end, at least seg_min_s into the segment and past end; the latest such point, or 0 for none. */
static size_t seg_cut(const pn_asr_stream *s, size_t end, size_t pass_end)
{
    size_t win = (size_t)(s->rate / 10), need = (size_t)llround(SEG_PAUSE_S * 10), nw = win ? pass_end / win : 0;
    if (nw == 0 || pass_end > s->n)
        return 0;
    double loudest = 0;
    for (size_t w = 0; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[w * win + i]);
        loudest = sum / win > loudest ? sum / win : loudest;
    }
    double floor = loudest * 0.1 > 1e-3 ? loudest * 0.1 : 1e-3;
    size_t w0 = end > need * win ? (end - need * win) / win : 0, run = 0, best = 0;
    for (size_t w = w0; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[w * win + i]);
        if (sum / win < floor) {
            run++;
            continue;
        }
        size_t c = (w - run + need) * win;   /* SEG_PAUSE_S into the quiet run this sound ends */
        if (run >= need && c > end && (double)(c - s->seg_at) >= s->seg_min_s * s->rate)
            best = c;
        run = 0;
    }
    return best;
}

/* One re-decode of aud[from, from + len) with `prefix`; the raw output and the transcript replace the old. */
static int redecode(pn_asr_stream *s, size_t from, size_t len, const char *prefix)
{
    float *x = NULL;
    const float *y = NULL;
    size_t m = 0;
    double t0 = now_ms();
    if (s->mode == PN_ASR_STREAM_DICTATE && from == 0 ? pn_resampler_run(s->rs, s->aud, len, &y, &m) != 0
                                                   : pn_resample(s->aud + from, len, s->rate, ASR_RATE, &x, &m) != 0)
        return -1;
    if (getenv("PN_ASR_TRACE"))
        pn_logf("qwen3-asr stream: chunk %d, %.2f s of audio at %d Hz, resample %.1f ms\n", s->chunk_id,
                (double)len / s->rate, s->rate, now_ms() - t0);
    pn_asr_result r;
    char *raw = NULL;
    pn_asr_cache *cache = s->mode == PN_ASR_STREAM_DICTATE ? s->cache : NULL;
    int dict = s->mode == PN_ASR_STREAM_DICTATE;   /* the last pass's ids: a draft of this one's text */
    pn_asr_opts o = s->opts;
    if (!dict && (o.max_new_tokens <= 0 || o.max_new_tokens > WAKE_MAX_TOKENS))
        o.max_new_tokens = WAKE_MAX_TOKENS;   /* a wake pass needs only the first words */
    const float *pcm = x ? x : y;
    pn_state *st = s->state;
    size_t at = 0;   /* segments: the live one's first 16 kHz sample */
    if (dict && s->segs > 0) {
        at = (size_t)((double)s->seg_at * ASR_RATE / s->rate);
#if defined(PN_ASR_SEG_RED) && PN_ASR_SEG_RED == 1   /* red: the live pass reads all the audio, not its segment */
        at = 0;
#endif
        at = at < m ? at : m;
        st = s->seg_state;
        cache = s->seg_cache;
    }
    int rc = pn_asr_pass_draft(s->model, st, pcm + at, m - at, &o, prefix, cache, dict ? s->ids : NULL,
                               dict ? s->n_ids : 0, dict && finish_mode() == FINISH_EXACT, &r, &raw);
    if (rc == 0 && dict && s->segs > 0)
        prime(s, y, m);   /* y is the resampler's: the whole audio at 16 kHz */
    free(x);
    if (rc != 0)
        return -1;
    free(s->raw);
    free(s->seg_text);
    s->raw = raw;
    s->seg_text = r.text;
    if (compose_text(s) != 0)
        return -1;
    int k = 0;
    const int *ids = pn_asr_last_ids(&k);
    int *g = k > 0 ? realloc(s->ids, (size_t)k * sizeof(int)) : s->ids;
    if (g) {
        s->ids = g;
        memcpy(s->ids, ids, (size_t)k * sizeof(int));
    }
    s->n_ids = g ? k : 0;
    s->greedy = pn_asr_last_greedy() == 1;
    s->updates++;
    s->decoded_end = s->base + from + len;
    return 0;
}

pn_asr_stream *pn_asr_stream_open(pn_model *model, pn_state *state, int sample_rate, const pn_asr_opts *opts,
                                  const pn_asr_stream_opts *so, char *err, size_t err_cap)
{
    const pn_qwen3_asr_model *a = model ? model->asr : NULL;
    double interval = so && so->interval_s > 0 ? so->interval_s : 2.0;
    double window = so && so->window_s > 0 ? so->window_s : 3.0;
    int mode = so ? so->mode : PN_ASR_STREAM_DICTATE;
    const char *why = !a ? "not a speech-recognition model" : !state ? "no state"
                    : sample_rate < 8000 || sample_rate > 192000 ? "sample_rate must be 8000-192000"
                    : interval < 0.5 || interval > 30 ? "interval_s must be 0.5-30"
                    : window < 1 || window > 30 ? "window_s must be 1-30"
                    : mode != PN_ASR_STREAM_DICTATE && mode != PN_ASR_STREAM_WAKE ? "unknown mode" : NULL;
    double pass = a ? pn_asr_pass_seconds(pn_dense_session_max_seq(&model->config), &a->hp) : 0;
    if (!why && pass < interval)
        why = "the context holds no chunk of audio";
    pn_asr_stream *s = why ? NULL : calloc(1, sizeof(*s));
    if (!why && !s)
        why = "out of memory";
    if (why) {
        if (err && err_cap)
            snprintf(err, err_cap, "%s", why);
        return NULL;
    }
    s->model = model;
    s->state = state;
    if (opts)
        s->opts = *opts;
    s->language = dup_or_null(opts ? opts->language : NULL);
    s->context = dup_or_null(opts ? opts->context : NULL);
    s->opts.language = s->language;
    s->opts.context = s->context;
    s->rate = sample_rate;
    s->mode = mode;
    s->chunk = (size_t)llround(interval * sample_rate);
    s->window = (size_t)llround(window * sample_rate);
    s->max_keep = (size_t)(pass * sample_rate);
    s->text = strdup("");
    s->seg_text = strdup("");
    s->seg_min_s = pn_asr_segment_min_s(model);   /* dictation passes only (a wake pass reads its window) */
    s->cache = pn_asr_cache_new();
    s->rs = pn_resampler_new(sample_rate, ASR_RATE);
    if (!s->text || !s->seg_text || !s->cache || !s->rs) {
        pn_asr_stream_close(s);
        return NULL;
    }
    return s;
}

static int append(pn_asr_stream *s, const float *pcm, size_t n)
{
    if (s->n + n > s->cap) {
        size_t cap = (s->n + n) * 2;
        float *g = realloc(s->aud, cap * sizeof(float));
        if (!g)
            return -1;
        s->aud = g;
        s->cap = cap;
    }
    memcpy(s->aud + s->n, pcm, n * sizeof(float));
    s->n += n;
    return 0;
}

/* Wake: keep only the last window. */
static void trim_window(pn_asr_stream *s)
{
    if (s->n <= s->window)
        return;
    size_t drop = s->n - s->window;
    memmove(s->aud, s->aud + drop, s->window * sizeof(float));
    s->n = s->window;
    s->base += drop;
}

int pn_asr_stream_append(pn_asr_stream *s, const float *pcm, size_t n)
{
    if (!s || (!pcm && n))
        return -1;
    if (s->mode == PN_ASR_STREAM_DICTATE && s->n + n > s->max_keep)
        return -2;
    if (n && append(s, pcm, n) != 0)
        return -1;
    if (s->mode == PN_ASR_STREAM_WAKE) {
        s->done += n;
        trim_window(s);   /* the update reads only the last window */
    }
    return 0;
}

/* Wake: where the pass over the kept audio starts: 0.1 s before the first sound that follows WAKE_PAUSE_S of quiet
 * (100 ms windows under 10 % of the loudest and 1e-3, as trailing_silence), the session's start counting as quiet
 * before it; s->n when there is none (speech across the window's start, or no sound). */
static size_t wake_start(const pn_asr_stream *s)
{
    size_t win = (size_t)(s->rate / 10), nw = win ? s->n / win : 0;
    double loudest = 0;
    for (size_t w = 0; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[w * win + i]);
        loudest = sum / win > loudest ? sum / win : loudest;
    }
    double floor = loudest * 0.1 > 1e-3 ? loudest * 0.1 : 1e-3;
    size_t need = (size_t)llround(WAKE_PAUSE_S * 10), quiet = s->base == 0 ? need : 0;
    for (size_t w = 0; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[w * win + i]);
        if (sum / win < floor) {
            quiet++;
        } else if (quiet >= need) {
            return w > 0 ? (w - 1) * win : 0;
        } else {
            quiet = 0;
        }
    }
    return s->n;
}

/* The re-decodes due: the reference's one per whole chunk, or (catch_up) one to the latest whole chunk. */
static int run(pn_asr_stream *s, int catch_up)
{
    double t0 = now_ms();
    int rc = 0;
    if (s->mode == PN_ASR_STREAM_WAKE) {
        if (s->done >= s->chunk) {
            s->done = 0;
            size_t from = wake_start(s);   /* the kept audio is at most the window */
            if (from < s->n) {
                rc = redecode(s, from, s->n - from, "");
                s->wake_from = s->base + from;
            } else {   /* nothing here can be the wake word: heard, and no text */
                char *none = strdup("");
                rc = none ? 0 : -1;
                if (none) {
                    free(s->text);
                    s->text = none;
                }
                s->decoded_end = s->base + s->n;
            }
            s->stable = 0;
        }
    } else {
        while (rc == 0 && s->n - s->done >= s->chunk) {
            size_t k = catch_up ? (s->n - s->done) / s->chunk : 1;
            size_t end = s->decoded_end - s->base;   /* where the last pass's audio ends */
            if (s->raw && end > 0 && end <= s->done &&
                trailing_silence(s) * s->rate + 0.5 >= (double)(s->n - end) + QUIET_PASS_S * s->rate) {
                s->done += k * s->chunk;   /* nothing but quiet since a pass that ended on quiet: no pass */
                s->chunk_id += (int)k;
                if (finish_mode() == FINISH_EXACT && s->pre_end != end && !exact_from_live(s)) {
                    pn_asr_result_free(&s->pre);   /* the exact finish now, in the quiet, not after it */
                    s->pre_end = exact_finish(s, end, &s->pre) == 0 ? end : 0;
                }
                continue;
            }
            size_t pass_end = s->done + k * s->chunk, cut = 0;
            if (s->seg_min_s > 0 && s->raw && end > s->seg_at && end <= s->done) {
                if ((double)(end - s->seg_at) >= s->seg_min_s * s->rate && quiet_before(s, end) >= SEG_PAUSE_S - 1e-6)
                    seg_end(s, end, pass_end);   /* the last pass ended on a pause: a new segment */
                else
                    cut = seg_cut(s, end, pass_end);   /* a pause in the new audio: this pass ends there */
            }
            char *prefix = next_prefix(s);
            s->done = pass_end;
            rc = prefix ? redecode(s, 0, cut ? cut : s->done, prefix) : -1;
            free(prefix);
            if (rc == 0) {
                s->chunk_id += (int)k;
                if (cut && seg_end(s, cut, pass_end) == 0) {   /* that was the segment's last pass: the next one's */
                    s->seg_chunk0 = s->chunk_id - (int)k;        /* first pass, over these chunks, comes now */
                    prefix = next_prefix(s);
                    rc = prefix ? redecode(s, 0, s->done, prefix) : -1;
                    free(prefix);
                }
                set_stable(s);
            }
        }
    }
    s->decode_ms = s->updates ? now_ms() - t0 : 0;
    return rc == 0 ? s->updates : -1;
}

int pn_asr_stream_push(pn_asr_stream *s, const float *pcm, size_t n)
{
    if (!s || (!pcm && n))
        return -1;
    s->updates = 0;
    s->decode_ms = 0;
    int rc = pn_asr_stream_append(s, pcm, n);
    return rc != 0 ? rc : run(s, 0);
}

int pn_asr_stream_update(pn_asr_stream *s)
{
    if (!s)
        return -1;
    s->updates = 0;
    s->decode_ms = 0;
    return run(s, 1);
}

/* Trailing 100 ms windows of aud[0, end) whose mean |x| is under 10 % of the loudest of its windows (and 1e-3), the
 * split's measure. */
static double quiet_before(const pn_asr_stream *s, size_t end)
{
    size_t win = (size_t)(s->rate / 10), nw = win ? end / win : 0;
    if (nw == 0)
        return 0;
    double loudest = 0;
    for (size_t w = 0; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[end - (w + 1) * win + i]);
        loudest = sum / win > loudest ? sum / win : loudest;
    }
    double floor = loudest * 0.1 > 1e-3 ? loudest * 0.1 : 1e-3;
    size_t quiet = 0;
    for (size_t w = 0; w < nw; w++) {
        double sum = 0;
        for (size_t i = 0; i < win; i++)
            sum += fabsf(s->aud[end - (w + 1) * win + i]);
        if (sum / win >= floor)
            break;
        quiet++;
    }
    return quiet * 0.1;
}

static double trailing_silence(const pn_asr_stream *s)
{
    return quiet_before(s, s->n);
}

void pn_asr_stream_segs_get(const pn_asr_stream *s, pn_asr_stream_segs *out)
{
    memset(out, 0, sizeof(*out));
    if (!s)
        return;
    out->segs = s->segs;
    out->seg_at = s->seg_at;
    out->ended_at = s->ended_at;
    out->primed = s->primed;
    out->kept = pn_asr_cache_kept(s->cache);
}

void pn_asr_stream_get(const pn_asr_stream *s, pn_asr_stream_info *out)
{
    memset(out, 0, sizeof(*out));
    if (!s)
        return;
    out->text = s->text;
    out->stable_bytes = s->stable;
    out->mode = s->mode;
    out->updates = s->updates;
    out->audio_s = (double)(s->base + s->n) / s->rate;
    out->decoded_s = (double)s->decoded_end / s->rate;
    out->decode_ms = s->decode_ms;
    out->silence_s = trailing_silence(s);
}

int pn_asr_stream_dictate(pn_asr_stream *s, double start_s)
{
    if (!s || s->mode != PN_ASR_STREAM_WAKE || start_s < 0)
        return -1;
    double at = start_s * s->rate;
    if (at < (double)s->base || at > (double)(s->base + s->n))
        return -1;
    if (at < (double)s->wake_from)
        at = (double)s->wake_from;   /* not the speech before the pause the wake word followed */
    size_t from = (size_t)llround(at) - s->base;
    from = from > s->n ? s->n : from;
    memmove(s->aud, s->aud + from, (s->n - from) * sizeof(float));
    s->n -= from;
    s->base += from;
    s->mode = PN_ASR_STREAM_DICTATE;
    s->done = 0;
    s->decoded_end = s->base;   /* the dictation has decoded nothing yet */
    s->chunk_id = 0;
    pn_asr_cache_clear(s->cache);
    pn_resampler_reset(s->rs);
    free(s->raw);
    s->raw = NULL;
    s->n_ids = 0;
    s->greedy = 0;
    s->segs = 0;
    s->seg_at = 0;
    s->seg_chunk0 = 0;
    s->primed = 0;
    free(s->done_text);
    free(s->done_raw);
    s->done_text = s->done_raw = NULL;
    free(s->seg_text);
    s->seg_text = strdup("");
    free(s->text);
    s->text = strdup("");
    s->stable = 0;
    return s->text && s->seg_text ? 0 : -1;
}

/* The audio after the last re-decode is quiet (and there was one). */
static int tail_quiet(const pn_asr_stream *s)
{
    size_t end = s->decoded_end - s->base;
    return s->raw && end > 0 && end <= s->n && trailing_silence(s) * s->rate + 0.5 >= (double)(s->n - end);
}

/* The last re-decode already is the exact finish: it was the plain decode of its audio (greedy), what came after it
 * is quiet, and nothing is past full scale (the offline decode would normalise). */
static int exact_from_live(const pn_asr_stream *s)
{
    if (s->segs > 0 || !s->greedy || !tail_quiet(s))   /* segments: the live pass read only the last one */
        return 0;
    for (size_t i = 0; i < s->n; i++)
        if (fabsf(s->aud[i]) > 1.0f)
            return 0;
    return 1;
}

/* The finish's result: the last re-decode's raw output, parsed. 0, or -1. */
static int live_result(const pn_asr_stream *s, pn_asr_result *out, double tail_s)
{
    const char *forced = s->opts.language && s->opts.language[0] ? s->opts.language : NULL;
    if (s->opts.no_repetition_fix) {
        out->text = strdup(s->raw);
        if (forced)
            snprintf(out->language, sizeof(out->language), "%s", forced);
    } else {
        out->text = pn_asr_parse_output(s->raw, forced, out->language, sizeof(out->language), &out->no_speech);
    }
    if (s->segs > 0 && out->text) {   /* the ended segments' text, then the last one's */
        free(out->text);
        out->text = strdup(s->text);
    }
    out->audio_s = (double)s->n / s->rate;
    out->n_tokens = s->n_ids;
    if (getenv("PN_ASR_TRACE"))
        pn_logf("qwen3-asr stream: finish from the live text (%.2f s decoded, %.2f s %s)\n",
                (double)(s->decoded_end - s->base) / s->rate, tail_s,
                tail_s > 0 ? "quiet after" : "in one more pass");
    return out->text ? 0 : -1;
}

/* The offline text of aud[0, end) through pn_asr_finish (the cache's rows, the live raw text as a draft). */
static int exact_finish(pn_asr_stream *s, size_t end, pn_asr_result *out)
{
    const float *y = NULL;
    size_t m = 0;
    memset(out, 0, sizeof(*out));
    if (pn_resampler_run(s->rs, s->aud, end, &y, &m) != 0)
        return -1;
    if (s->segs == 0)
        return pn_asr_finish(s->model, s->state, y, m, ASR_RATE, &s->opts, s->cache, s->ids, s->n_ids, out);
    char *raw = join_text(s->done_raw, raw_text_part(s->raw));   /* segments: their raw texts joined, the draft */
    int nd = 0, *ids = raw ? pn_asr_text_ids(s->model, raw, &nd) : NULL;
    int rc = pn_asr_finish(s->model, s->state, y, m, ASR_RATE, &s->opts, s->cache, ids, ids ? nd : 0, out);
    free(ids);
    free(raw);
    return rc;
}

int pn_asr_stream_finish(pn_asr_stream *s, pn_asr_result *out)
{
    memset(out, 0, sizeof(*out));
    if (!s || s->n == 0)
        return -1;
    int how = s->mode == PN_ASR_STREAM_DICTATE ? finish_mode() : FINISH_OFFLINE;
    if (how == FINISH_LIVE) {
        if (tail_quiet(s))
            return live_result(s, out, (double)(s->n - (s->decoded_end - s->base)) / s->rate);
        char *prefix = next_prefix(s);   /* only the tail is new: one more live pass over all the audio */
        int rc = prefix ? redecode(s, 0, s->n, prefix) : -1;
        free(prefix);
        if (rc != 0)
            return -1;
        s->done = s->n;
        return live_result(s, out, 0);
    }
    if (how == FINISH_EXACT && exact_from_live(s))
        return live_result(s, out, (double)(s->n - (s->decoded_end - s->base)) / s->rate);
    if (how == FINISH_EXACT) {   /* a quiet tail is left out: the audio to the last pass, made in the quiet if it was */
        size_t end = tail_quiet(s) ? s->decoded_end - s->base : s->n;
        if (s->pre_end && s->pre_end == end) {
            *out = s->pre;
            memset(&s->pre, 0, sizeof(s->pre));
            s->pre_end = 0;
            if (getenv("PN_ASR_TRACE"))
                pn_logf("qwen3-asr stream: exact finish made in the quiet (%.2f s)\n", (double)end / s->rate);
            return out->text ? 0 : -1;
        }
        return exact_finish(s, end, out);
    }
    return pn_asr_transcribe(s->model, s->state, s->aud, s->n, s->rate, &s->opts, NULL, NULL, out);
}

void pn_asr_stream_close(pn_asr_stream *s)
{
    if (!s)
        return;
    free(s->aud);
    free(s->raw);
    free(s->text);
    free(s->language);
    free(s->context);
    free(s->ids);
    pn_asr_result_free(&s->pre);
    pn_asr_cache_free(s->cache);
    pn_asr_cache_free(s->seg_cache);
    pn_state_free(s->seg_state);
    free(s->seg_text);
    free(s->done_text);
    free(s->done_raw);
    pn_resampler_free(s->rs);
    free(s);
}
