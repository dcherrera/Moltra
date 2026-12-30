/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr.c
 * @brief  Qwen3-ASR transcription on a loaded model: PCM -> 16 kHz, peak normalised, at least 0.5 s -> Whisper
 *         log-mel -> audio encoder -> the reference prompt with one <|audio_pad|> row per audio token replaced by
 *         its embedding -> batched prefill -> greedy decode to a stop token -> the reference repetition fix and
 *         parse. Also pn_transcribe (the plain wrapper) and the audio helpers of moltra.h.
 *
 * Audio past 1200 s is split at a low-energy point near each 1200 s mark (the reference split_audio_into_chunks);
 * the pieces' texts are joined. pn_asr_pass (qwen3_asr_pass.h) is one piece over prepared audio with an optional
 * assistant prefix, for the live stream.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../include/moltra.h"
#include "../audio/log_mel.h"
#include "../audio/resample.h"
#include "../audio/wav.h"
#include "../core/bpe_pretokenize.h"
#include "../core/bpe_specials.h"
#include "../core/engine.h"
#include "../core/pn_log.h"
#include "llama.h"
#include "qwen3_asr_load.h"
#include "qwen3_asr_parse.h"
#include "qwen3_asr_cache.h"
#include "qwen3_asr_pass.h"

#define MAX_SECONDS 1200.0
#define MIN_SECONDS 0.5
#define DEFAULT_MAX_NEW 1024
#define SPLIT_SLACK_SECONDS 10.0   /* each cut moves up to 5 s, so a piece is at most MAX_SECONDS + 10 s */
#define PROMPT_ROWS 256            /* the prompt around the audio rows, a short context text included */

/* Ring rows a piece cut near `seconds` needs: its audio rows (the cut may move it up to the slack), the prompt, the
 * default new tokens. */
static int ring_need(double seconds, const pn_asr_hparams *hp)
{
    int frames = (int)((seconds + SPLIT_SLACK_SECONDS) * hp->sample_rate / hp->hop) + 1;
    return pn_asr_encoder_tokens(frames) + PROMPT_ROWS + DEFAULT_MAX_NEW;
}

int pn_asr_ring_cap(int ctx_cap, const pn_asr_hparams *hp)
{
    if (!hp || hp->sample_rate <= 0 || hp->hop <= 0)
        return ctx_cap;
    int need = ring_need(MAX_SECONDS, hp);
    return ctx_cap > 0 && ctx_cap < need ? ctx_cap : need;
}

double pn_asr_pass_seconds(int ring, const pn_asr_hparams *hp)
{
    if (!hp || hp->sample_rate <= 0 || hp->hop <= 0)
        return MAX_SECONDS;
    double s = MAX_SECONDS;   /* whole seconds down from the reference limit (at most 1200 steps) */
    while (s > 0 && ring_need(s, hp) > ring)
        s -= 1.0;
    return s;
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    uint32_t *v;
    int n, cap;
} tok_list;

static int push(tok_list *t, uint32_t id)
{
    if (t->n == t->cap) {
        int cap = t->cap ? t->cap * 2 : 256;
        uint32_t *g = realloc(t->v, (size_t)cap * sizeof(uint32_t));
        if (!g)
            return -1;
        t->v = g;
        t->cap = cap;
    }
    t->v[t->n++] = id;
    return 0;
}

static int push_text(pn_model *m, tok_list *t, const char *s)
{
    int n = 0, rc = 0;
    int *ids = pn_bpe_encode(m->tokenizer, s, &n);
    for (int i = 0; ids && i < n && rc == 0; i++)
        rc = push(t, (uint32_t)ids[i]);
    free(ids);
    return ids || n == 0 ? rc : -1;
}

/* <|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|> pad x n <|audio_end|><|im_end|>\n
 * <|im_start|>assistant\n [language X<asr_text>]. *audio_at = the first pad position. */
static int build_prompt(pn_model *m, const pn_asr_hparams *hp, int n_audio, const pn_asr_opts *o, tok_list *t,
                        int *audio_at)
{
    int rc = push(t, hp->tok_im_start) || push_text(m, t, "system\n") ||
             (o && o->context && o->context[0] && push_text(m, t, o->context)) || push(t, hp->tok_im_end) ||
             push_text(m, t, "\n") || push(t, hp->tok_im_start) || push_text(m, t, "user\n") ||
             push(t, hp->tok_audio_start);
    *audio_at = t->n;
    for (int i = 0; i < n_audio && rc == 0; i++)
        rc = push(t, hp->tok_audio_pad);
    rc = rc || push(t, hp->tok_audio_end) || push(t, hp->tok_im_end) || push_text(m, t, "\n") ||
         push(t, hp->tok_im_start) || push_text(m, t, "assistant\n");
    if (rc == 0 && o && o->language && o->language[0]) {
        char forced[64];
        snprintf(forced, sizeof(forced), "language %s", o->language);
        rc = push_text(m, t, forced) || push(t, hp->tok_asr_text);
    }
    return rc ? -1 : 0;
}

/* 16 kHz, peak-normalised (the reference float_range_normalize). */
static float *prepare_pcm(const float *pcm, size_t n, int rate, int want_rate, size_t *n_out)
{
    float *x = NULL;
    size_t m = 0;
    if (pn_resample(pcm, n, rate, want_rate, &x, &m) != 0)
        return NULL;
    float peak = 0.0f;
    for (size_t i = 0; i < m; i++)
        peak = fabsf(x[i]) > peak ? fabsf(x[i]) : peak;
    for (size_t i = 0; peak > 1.0f && i < m; i++)
        x[i] /= peak;
    *n_out = m;
    return x;
}

/* PN_ASR_DUMP=<dir>: raw f32 stage dumps for parity checks against a reference (mel, encoder output, step-0 logits). */
static void dump_stage(const char *name, const float *v, size_t n)
{
    const char *dir = getenv("PN_ASR_DUMP");
    if (!dir || !dir[0])
        return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(v, sizeof(float), n, f);
        fclose(f);
    }
}

static int argmax(const float *v, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return best;
}

/* PN_ASR_DUMP: steps.txt, each step's top two tokens and their logit gap (a near tie or a real disagreement). */
static FILE *dump_steps_open(void)
{
    const char *dir = getenv("PN_ASR_DUMP");
    if (!dir || !dir[0])
        return NULL;
    char path[1024];
    snprintf(path, sizeof(path), "%s/steps.txt", dir);
    return fopen(path, "w");
}

static void dump_step(FILE *f, int step, const float *v, int n)
{
    if (!f || n < 2)
        return;
    int a = argmax(v, n), b = a == 0;
    for (int i = 0; i < n; i++)
        if (i != a && v[i] > v[b])
            b = i;
    fprintf(f, "%d %d %.6f %d %.6f %.6f\n", step, a, v[a], b, v[b], v[a] - v[b]);
}

static int is_stop(const pn_asr_hparams *hp, uint32_t t)
{
    return t == hp->tok_stop[0] || t == hp->tok_stop[1] || t == hp->tok_im_end;
}

typedef struct {
    char *raw;
    size_t len, cap, streamed;   /* bytes of visible text already handed to on_delta */
    int forced;
} raw_text;

static int append_raw(raw_text *r, const char *piece)
{
    size_t n = strlen(piece);
    if (r->len + n + 1 > r->cap) {
        size_t cap = (r->len + n + 1) * 2;
        char *g = realloc(r->raw, cap);
        if (!g)
            return -1;
        r->raw = g;
        r->cap = cap;
    }
    memcpy(r->raw + r->len, piece, n + 1);
    r->len += n;
    return 0;
}

char *pn_asr_token_bytes(ft_tokenizer *tok, int id)
{
    char *sym = ft_decode(tok, &id, 1);
    if (!sym || ft_get_model_type(tok) != 0)   /* 0: byte-level BPE */
        return sym;
    char *bytes = gpt2_bytes_decode(sym);
    free(sym);
    return bytes;
}

/* Hand on_delta the transcript text decoded since the last call (after "<asr_text>" unless forced), up to the last
 * whole UTF-8 character. */
static int stream_delta(raw_text *r, pn_asr_delta_fn fn, void *user)
{
    const char *tag = r->forced ? r->raw : strstr(r->raw, "<asr_text>");
    if (!fn || !tag)
        return 0;
    size_t start = (size_t)(tag - r->raw) + (r->forced ? 0 : 10);
    if (r->streamed < start)
        r->streamed = start;
    size_t end = r->streamed + pn_asr_utf8_whole(r->raw + r->streamed, r->len - r->streamed);
    if (end <= r->streamed)
        return 0;
    char held = r->raw[end];
    r->raw[end] = 0;
    int stop = fn(r->raw + r->streamed, user);
    r->raw[end] = held;
    r->streamed = end;
    return stop;
}

/* Prefill the prompt (audio rows from emb) and decode greedily. With keep > 0 the state's first keep rows are this
 * prompt's (qwen3_asr_cache.h): the state rewinds to them and only the rest is prefilled. Returns tokens generated,
 * or -1. */
static int decode(pn_model *m, pn_state *st, const pn_asr_hparams *hp, const tok_list *t, int audio_at, int n_audio,
                  const float *emb, int keep, int max_new, pn_asr_delta_fn fn, void *user, raw_text *raw,
                  double *prefill_s)
{
    pn_asr_decoder dec;
    unsigned char *use = calloc((size_t)t->n, 1);
    float *logits = malloc((size_t)m->config.n_vocab * sizeof(float));
    if (!use || !logits || keep < 0 || keep >= t->n || keep > audio_at + n_audio ||
        pn_asr_decoder_cpu(&dec, m, st) != 0) {
        free(use);
        free(logits);
        return -1;
    }
    memset(use + audio_at, 1, (size_t)n_audio);
    int skip_audio = keep > audio_at ? keep - audio_at : 0;
    double t0 = now_s();
    if (keep > 0)
        st->pos = keep;
    int ok = (keep > 0 || dec.reset(dec.ctx) == 0) &&
             dec.prefill(dec.ctx, t->v + keep, emb + (size_t)skip_audio * (size_t)dec.d_model, use + keep, t->n - keep,
                         logits, NULL) == 0;
    free(use);
    *prefill_s = now_s() - t0;
    int n = ok ? 0 : -1;
    if (ok)
        dump_stage("logits0.f32", logits, (size_t)dec.n_vocab);
    FILE *steps = ok ? dump_steps_open() : NULL;
    for (; ok && n < max_new; n++) {
        int tok = argmax(logits, dec.n_vocab);
        dump_step(steps, n, logits, dec.n_vocab);
        if (is_stop(hp, (uint32_t)tok))
            break;
        char *piece = pn_asr_token_bytes(m->tokenizer, tok);
        int bad = !piece || append_raw(raw, piece) != 0;
        free(piece);
        if (bad || stream_delta(raw, fn, user) != 0 || dec.step(dec.ctx, (uint32_t)tok, logits, NULL) != 0)
            break;
    }
    if (steps)
        fclose(steps);
    pn_asr_decoder_close(&dec);
    free(logits);
    return n;
}


/* One pass over prepared 16 kHz audio (at least 0.5 s). */
/* Prefix text after the assistant turn (special tokens recognised, as the reference tokenizer encodes it). */
static int push_prefix(pn_model *m, tok_list *t, const char *prefix)
{
    if (!prefix || !prefix[0])
        return 0;
    int n = 0, rc = 0;
    int *ids = pn_bpe_encode_specials(m->tokenizer, prefix, &n);
    for (int i = 0; ids && i < n && rc == 0; i++)
        rc = push(t, (uint32_t)ids[i]);
    free(ids);
    return ids || n == 0 ? rc : -1;
}

/* prefix + generated text, as one string (the raw the parse and the next re-feed read). */
static char *join_prefix(const char *prefix, const char *gen)
{
    size_t a = prefix ? strlen(prefix) : 0, b = strlen(gen);
    char *s = malloc(a + b + 1);
    if (s) {
        memcpy(s, prefix ? prefix : "", a);
        memcpy(s + a, gen, b + 1);
    }
    return s;
}

/* The encoder rows of x[0, m): *emb (n_audio rows; *own when the caller frees it, else the cache's), *stable the
 * leading rows the cache kept. 0, or -1. */
static int features(const pn_qwen3_asr_model *a, const float *x, size_t m, pn_asr_cache *cache, const float **emb,
                    float **own, int *n_audio, int *stable)
{
    const pn_asr_hparams *hp = &a->hp;
    const pn_asr_ops *ops = a->ops ? a->ops : pn_asr_ops_host();
    *own = NULL;
    *stable = 0;
    if (cache)
        return pn_asr_cache_encode(cache, ops, hp, &a->enc, x, m, emb, n_audio, stable);
    int frames = (int)pn_log_mel_frames(m, hp->hop), chunks = (frames + hp->chunk_frames - 1) / hp->chunk_frames;
    float *mel = malloc((size_t)hp->n_mels * (size_t)frames * sizeof(float));
    float *e = malloc((size_t)chunks * PN_ASR_CHUNK_TOKENS * (size_t)hp->out_dim * sizeof(float));
    int rc = mel && e && pn_log_mel(x, m, hp->sample_rate, hp->n_fft, hp->hop, hp->n_mels, mel) == 0 &&
                     pn_asr_encode(ops, hp, &a->enc, mel, frames, e, n_audio) == 0
                 ? 0 : -1;
    if (rc == 0)
        dump_stage("mel.f32", mel, (size_t)hp->n_mels * (size_t)frames);
    free(mel);
    if (rc != 0) {
        free(e);
        return -1;
    }
    *emb = *own = e;
    return 0;
}

static int transcribe_piece(pn_model *model, pn_state *state, const pn_qwen3_asr_model *a, const float *x, size_t m,
                            const pn_asr_opts *opts, const char *prefix, pn_asr_cache *cache, pn_asr_delta_fn on_delta,
                            void *user, pn_asr_result *out, char **raw_out)
{
    char *full = NULL;
    const pn_asr_hparams *hp = &a->hp;
    const float *emb = NULL;
    float *own = NULL;
    tok_list t = { 0 };
    raw_text raw = { calloc(1, 1), 0, 1, 0, opts && opts->language && opts->language[0] };
    int rc = -1, n_audio = 0, audio_at = 0, stable = 0;
    double t0 = now_s();
    if (!raw.raw || features(a, x, m, cache, &emb, &own, &n_audio, &stable) != 0 ||
        model->config.n_embd != hp->out_dim)
        goto out;
    dump_stage("enc_out.f32", emb, (size_t)n_audio * (size_t)hp->out_dim);
    out->encode_s = now_s() - t0;
    if (build_prompt(model, hp, n_audio, opts, &t, &audio_at) != 0 || push_prefix(model, &t, prefix) != 0)
        goto out;
    int keep = cache ? pn_asr_cache_keep(cache, state, t.v, audio_at, stable) : 0;
    state->asr_tag = 0;   /* tagged again once this decode is whole */
    double t1 = now_s();
    int max_new = opts && opts->max_new_tokens > 0 ? opts->max_new_tokens : DEFAULT_MAX_NEW;
    int room = pn_dense_session_max_seq(&model->config) - t.n;   /* never past the ring */
    if (room < 1) {
        pn_logf("qwen3-asr: the prompt (%d rows) does not fit the context (%d)\n", t.n,
                pn_dense_session_max_seq(&model->config));
        goto out;
    }
    max_new = max_new < room ? max_new : room;
    out->n_tokens = decode(model, state, hp, &t, audio_at, n_audio, emb, keep, max_new, on_delta, user, &raw,
                           &out->prefill_s);
    out->decode_s = now_s() - t1 - out->prefill_s;
    if (getenv("PN_ASR_TRACE"))   /* where a pass's time goes (live passes and the finish alike) */
        pn_logf("qwen3-asr pass: audio %.2f s, %d audio rows (%d kept), prompt %d rows, prefill %d rows %.0f ms, "
                "encode %.0f ms, %d tokens %.0f ms (%.1f ms/token)\n", (double)m / hp->sample_rate, n_audio, stable,
                t.n, t.n - keep, 1e3 * out->prefill_s, 1e3 * out->encode_s, out->n_tokens, 1e3 * out->decode_s,
                out->n_tokens > 0 ? 1e3 * out->decode_s / out->n_tokens : 0.0);
    if (out->n_tokens < 0 || (cache && pn_asr_cache_decoded(cache, state, t.v, audio_at, n_audio) != 0))
        goto out;
    const char *forced = raw.forced ? opts->language : NULL;
    if (!(full = join_prefix(prefix, raw.raw)))
        goto out;
    if (opts && opts->no_repetition_fix) {
        out->text = strdup(full);
        if (forced)
            snprintf(out->language, sizeof(out->language), "%s", forced);
    } else {
        out->text = pn_asr_parse_output(full, forced, out->language, sizeof(out->language), &out->no_speech);
    }
    rc = out->text ? 0 : -1;
    if (rc == 0 && raw_out) {
        *raw_out = full;
        full = NULL;
    }
out:
    free(full);
    free(own);
    free(t.v);
    free(raw.raw);
    return rc;
}

/* Fold one piece into the whole: texts joined with no separator, languages as "A,B" without repeats in a row. */
static int merge_piece(pn_asr_result *all, const pn_asr_result *p, int first)
{
    size_t a = all->text ? strlen(all->text) : 0, b = strlen(p->text);
    char *g = realloc(all->text, a + b + 1);
    if (!g)
        return -1;
    memcpy(g + a, p->text, b + 1);
    all->text = g;
    const char *last = strrchr(all->language, ',');
    last = last ? last + 1 : all->language;
    if (p->language[0] && strcmp(last, p->language) != 0) {
        size_t l = strlen(all->language);
        snprintf(all->language + l, sizeof(all->language) - l, "%s%s", l ? "," : "", p->language);
    }
    all->no_speech = (first || all->no_speech) && p->no_speech;
    all->n_tokens += p->n_tokens;
    all->encode_s += p->encode_s;
    all->prefill_s += p->prefill_s;
    all->decode_s += p->decode_s;
    return 0;
}

int pn_asr_transcribe(pn_model *model, pn_state *state, const float *pcm, size_t n, int sample_rate,
                      const pn_asr_opts *opts, pn_asr_delta_fn on_delta, void *user, pn_asr_result *out)
{
    memset(out, 0, sizeof(*out));
    const pn_qwen3_asr_model *a = model ? model->asr : NULL;
    if (!a || !state || !pcm || n == 0 || sample_rate <= 0) {
        pn_logf("pn_asr_transcribe: %s", a ? "no audio" : "not a speech-recognition model");
        return -1;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double pass = pn_asr_pass_seconds(pn_dense_session_max_seq(&model->config), &a->hp);
    if (pass < 1.0) {
        pn_logf("pn_asr_transcribe: the context (%d rows) holds no audio", pn_dense_session_max_seq(&model->config));
        return -1;
    }
    size_t m = 0, starts[256], min_n = (size_t)(MIN_SECONDS * a->hp.sample_rate);
    float *x = prepare_pcm(pcm, n, sample_rate, a->hp.sample_rate, &m), *piece = NULL;
    out->audio_s = (double)n / sample_rate;
    size_t k = x ? pn_asr_split_points(x, m, a->hp.sample_rate, pass, starts, 256) : 0;
    int rc = x && k > 0 ? 0 : -1;
    out->text = rc == 0 ? calloc(1, 1) : NULL;
    for (size_t i = 0; rc == 0 && i < k; i++) {
        size_t s = starts[i], e = i + 1 < k ? starts[i + 1] : m, len = e - s < min_n ? min_n : e - s;
        pn_asr_result p;
        memset(&p, 0, sizeof(p));
        free(piece);
        piece = calloc(len, sizeof(float));
        rc = piece ? 0 : -1;
        if (rc == 0) {
            memcpy(piece, x + s, (e - s) * sizeof(float));
            rc = transcribe_piece(model, state, a, piece, len, opts, NULL, NULL, on_delta, user, &p, NULL) ||
                 merge_piece(out, &p, i == 0);
        }
        free(p.text);
    }
    free(piece);
    free(x);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (rc == 0)   /* the loaded row's live real-time factor (model_stats.h) */
        pn_model_note_audio(model, (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9,
                            out->audio_s);
    if (rc != 0)
        pn_asr_result_free(out);
    return rc;
}

void pn_asr_result_free(pn_asr_result *r)
{
    if (r) {
        free(r->text);
        r->text = NULL;
    }
}

int pn_asr_pass(pn_model *model, pn_state *state, const float *pcm16k, size_t n, const pn_asr_opts *opts,
                const char *prefix, pn_asr_cache *cache, pn_asr_result *out, char **raw)
{
    memset(out, 0, sizeof(*out));
    if (raw)
        *raw = NULL;
    const pn_qwen3_asr_model *a = model ? model->asr : NULL;
    if (!a || !state || !pcm16k || n == 0) {
        pn_logf("pn_asr_pass: %s", a ? "no audio" : "not a speech-recognition model");
        return -1;
    }
    size_t min_n = (size_t)(MIN_SECONDS * a->hp.sample_rate), len = n < min_n ? min_n : n;
    float *x = calloc(len, sizeof(float));
    if (!x)
        return -1;
    memcpy(x, pcm16k, n * sizeof(float));
    out->audio_s = (double)n / a->hp.sample_rate;
    double audio_s = out->audio_s;
    int rc = transcribe_piece(model, state, a, x, len, opts, prefix, cache, NULL, NULL, out, raw);
    out->audio_s = audio_s;
    free(x);
    if (rc != 0)
        pn_asr_result_free(out);
    return rc;
}

char *pn_transcribe(pn_model *model, pn_state *state, const float *audio_samples, int n_samples, int sample_rate)
{
    pn_asr_result r;
    if (n_samples <= 0 || pn_asr_transcribe(model, state, audio_samples, (size_t)n_samples, sample_rate, NULL, NULL,
                                            NULL, &r) != 0)
        return NULL;
    return r.text;
}

int pn_audio_wav_decode(const void *bytes, size_t n, float **pcm, size_t *n_out, int *sample_rate)
{
    return pn_wav_decode(bytes, n, pcm, n_out, sample_rate);
}

int pn_audio_resample_16k(const float *in, size_t n, int rate, float **out, size_t *n_out)
{
    return pn_resample(in, n, rate, 16000, out, n_out);
}
