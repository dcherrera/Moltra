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
#include "llama_cuda_prof.h"

#define MAX_SECONDS 1200.0
#define MIN_SECONDS 0.5
#define DEFAULT_MAX_NEW 1024
#define SPLIT_SLACK_SECONDS 10.0   /* each cut moves up to 5 s, so a piece is at most MAX_SECONDS + 10 s */
#define PROMPT_ROWS 256            /* the prompt around the audio rows, a short context text included */

static _Thread_local int g_drafted, g_greedy, g_vpasses;   /* pn_asr_last_drafted, _greedy, _verify_passes */
static _Thread_local int *g_ids, g_n_ids, g_ids_cap;   /* pn_asr_last_ids */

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

/* Append a generated token's bytes to raw and hand on_delta what is new. 0, or nonzero to stop. */
static int emit(pn_model *m, raw_text *raw, pn_asr_delta_fn fn, void *user, int tok)
{
    char *piece = pn_asr_token_bytes(m->tokenizer, tok);
    int bad = !piece || append_raw(raw, piece) != 0;
    free(piece);
    return bad || stream_delta(raw, fn, user) != 0;
}

/* The draft index of the token expected after out[0, n), or -1. j: the index that was expected for out[n - 1]. In
 * step when the draft had out[n - 1] there; else the place nearest j after which the draft reads out's last two
 * tokens (one when n is 1). */
static int draft_sync(const int *draft, int nd, const uint32_t *out, int n, int j)
{
    if (j >= 0 && j < nd && (uint32_t)draft[j] == out[n - 1])
        return j + 1;
    int from = j > 8 ? j - 8 : 1;
    for (int k = 0; k < 2 * nd; k++) {   /* forward from `from`, then back from it */
        int p = k < nd ? from + k : from - (k - nd) - 1;
        if (p >= 1 && p <= nd && (uint32_t)draft[p - 1] == out[n - 1] &&
            (n < 2 || (p >= 2 && (uint32_t)draft[p - 2] == out[n - 2])))
            return p;
    }
    return -1;
}

#define VERIFY_MAX 256   /* draft rows per verify pass */
#define DRAFT_POOR 4     /* two later verify passes in a row that keep fewer draft tokens end the draft (then steps) */

/* qwen3_asr_pass.h. The prefix is the last pass's text re-encoded, so its ids may split the bytes otherwise. */
int pn_asr_draft_after_prefix(pn_model *m, const int *draft, int nd, const uint32_t *pre, int np)
{
    raw_text a = { 0 }, b = { 0 };
    int at = -1, bad = 0;
    for (int i = 0; !bad && i < np; i++) {
        char *piece = pn_asr_token_bytes(m->tokenizer, (int)pre[i]);
        bad = !piece || append_raw(&a, piece) != 0;
        free(piece);
    }
    for (int p = 0; !bad && p <= nd && b.len <= a.len; p++) {
        if (b.len == a.len) {
            at = memcmp(a.raw ? a.raw : "", b.raw ? b.raw : "", a.len) == 0 ? p : -1;
            break;
        }
        if (p == nd)
            break;
        char *piece = pn_asr_token_bytes(m->tokenizer, draft[p]);
        bad = !piece || append_raw(&b, piece) != 0;
        free(piece);
    }
    free(a.raw);
    free(b.raw);
    return bad ? -1 : at;
}

/* Prefill the prompt (audio rows from emb) and decode greedily. With keep > 0 the state's first keep rows are this
 * prompt's (qwen3_asr_cache.h): the state rewinds to them and only the rest is prefilled. With a draft (token ids
 * the text likely reads after the prompt, which ends on the live prefix's n_prefix token rows) the prefill's own
 * batched pass (the decoder's verify) checks the draft's rows appended to the prompt's, so the tokens the last pass
 * wrote cost no steps; later misses check the rest in batched passes, until two in a row keep fewer than
 * DRAFT_POOR. Every token kept is the argmax after the tokens before it, so the text is the greedy decode's; a
 * miss steps until the draft is found again. With
 * check_prefix the same pass checks the prefix: *agreed = how many leading prefix tokens are the greedy one after
 * the rows before them (-1: not checked); all of them = the prompt's text is what the plain decode would write.
 * out (max_new ids, NULL = none) gets the tokens generated; *drafted = tokens taken from the draft. Returns tokens
 * generated, or -1. */
static int decode(pn_model *m, pn_state *st, const pn_asr_hparams *hp, const tok_list *t, int audio_at, int n_audio,
                  const float *emb, int keep, int max_new, pn_asr_delta_fn fn, void *user, raw_text *raw,
                  const int *draft, int nd, int n_prefix, int check_prefix, uint32_t *out, double *prefill_s,
                  int *drafted, int *agreed)
{
    pn_asr_decoder dec;
    g_vpasses = 0;
    unsigned char *use = calloc((size_t)t->n, 1);
    float *logits = malloc((size_t)m->config.n_vocab * sizeof(float));
    *drafted = 0;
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
    const char *dump = getenv("PN_ASR_DUMP");
    int split = t->n - n_prefix - 1;   /* the row before the prefix */
    int check = check_prefix && n_prefix > 0 && dec.verify && split > keep && split >= audio_at + n_audio &&
                !(dump && dump[0]);
    int nc = 0, dp = 0;   /* the draft's first rows (it reads from after the prefix), checked in the prefill's pass */
    if (dec.verify && out && draft && nd > 0 && !(dump && dump[0])) {
        nc = nd - dp < max_new - 1 ? nd - dp : max_new - 1;
        nc = nc < VERIFY_MAX ? nc : VERIFY_MAX;
    }
    *agreed = -1;
    int rows_n = t->n - keep + nc, from = (check ? split : t->n - 1) - keep, ahead = 0, tok0 = -1;
    uint32_t *pv = check || nc > 0 ? malloc((size_t)rows_n * sizeof(uint32_t)) : NULL;
    unsigned char *pu = pv ? calloc((size_t)rows_n, 1) : NULL;
    int *g = pu ? malloc((size_t)(rows_n - from) * sizeof(int)) : NULL;   /* g[i]: the greedy after row from + i */
    int *ex = check && g ? malloc((size_t)n_prefix * sizeof(int)) : NULL;   /* the prefix: g's expected leading run */
    for (int i = 0; ex && i < n_prefix; i++)
        ex[i] = (int)t->v[split + 1 + i];
    int ok = keep > 0 || dec.reset(dec.ctx) == 0;
    const float *emb_k = emb + (size_t)skip_audio * (size_t)dec.d_model;
    if (ok && g) {
        memcpy(pv, t->v + keep, (size_t)(t->n - keep) * sizeof(uint32_t));
        for (int i = 0; i < nc; i++)
            pv[t->n - keep + i] = (uint32_t)draft[dp + i];
        memcpy(pu, use + keep, (size_t)(t->n - keep));
        int p0 = st->pos;
        if (dec.verify(dec.ctx, pv, emb_k, pu, rows_n, from, ex, ex ? n_prefix : 0, g) == 0) {
            int last = t->n - 1 - keep - from;   /* g[last]: the greedy after the prompt */
            if (check) {
                int a = 0;
                while (a < n_prefix && g[a] == (int)t->v[split + 1 + a])
                    a++;
                *agreed = a;
            }
            while (ahead < nc && g[last + ahead] == draft[dp + ahead] && !is_stop(hp, (uint32_t)draft[dp + ahead]))
                ahead++;
            tok0 = g[last];
            st->pos = t->n + ahead;   /* the prompt's rows and the kept draft rows */
            *drafted = ahead;
            memmove(g, g + last, (size_t)(ahead + 1) * sizeof(int));   /* g[0, ahead]: the tokens known */
        } else {
            st->pos = p0;   /* no batched pass on this decoder: the plain prefill */
            nc = 0;
            free(g);
            g = NULL;
        }
    }
    if (ok && !g)
        ok = dec.prefill(dec.ctx, t->v + keep, emb_k, use + keep, t->n - keep, logits, NULL) == 0;
    free(use);
    free(pv);
    free(pu);
    free(ex);
    *prefill_s = now_s() - t0;
    int n = ok ? 0 : -1;
    if (ok)
        dump_stage("logits0.f32", logits, (size_t)dec.n_vocab);
    FILE *steps = ok ? dump_steps_open() : NULL;
    int with_draft = ok && out && draft && nd > 0 && dec.verify && !steps;
    uint32_t *rows = with_draft ? malloc((VERIFY_MAX + 1) * sizeof(uint32_t)) : NULL;
    int *am = with_draft ? malloc((VERIFY_MAX + 1) * sizeof(int)) : NULL;
    with_draft = with_draft && rows && am;
    int tok = !ok ? 0 : tok0 >= 0 ? tok0 : argmax(logits, dec.n_vocab), j = 0, known = 0, poor = 0;
    while (ok && n < max_new) {
        dump_step(steps, n, logits, dec.n_vocab);
        if (is_stop(hp, (uint32_t)tok) || emit(m, raw, fn, user, tok) != 0)
            break;
        if (out)
            out[n] = (uint32_t)tok;
        if (++n >= max_new)
            break;
        if (known < ahead) {   /* the prefill's pass kept this token's row: the next one is known too */
            tok = g[++known];
            continue;
        }
        if (ahead > 0 && known == ahead) {   /* the draft index expected for out[n - 1] */
            j = dp + ahead;
            known++;
        }
        j = with_draft ? draft_sync(draft, nd, out, n, j) : -1;
        if (j >= 0 && j < nd) {
            int b = nd - j, pos0 = st->pos, i = 0, stop = 0;
            b = b < max_new - n ? b : max_new - n;
            b = b < VERIFY_MAX ? b : VERIFY_MAX;
            rows[0] = (uint32_t)tok;
            for (int k = 0; k < b; k++)
                rows[1 + k] = (uint32_t)draft[j + k];
            g_vpasses++;
            if (dec.verify(dec.ctx, rows, NULL, NULL, b + 1, 0, NULL, 0, am) == 0) {
                for (; i < b && am[i] == draft[j + i] && !is_stop(hp, (uint32_t)am[i]); i++) {
                    if ((stop = emit(m, raw, fn, user, am[i]) != 0))
                        break;
                    out[n++] = (uint32_t)am[i];
                }
                st->pos = pos0 + 1 + i;   /* tok's row and the drafted rows kept */
                *drafted += i;
                tok = am[i];   /* the greedy token after the last kept row */
                j += i;
#if !(defined(PN_ASR_SEG_RED) && PN_ASR_SEG_RED == 3)   /* red: check a missing draft to the end */
                poor = i < b && i < DRAFT_POOR ? poor + 1 : 0;
                if (poor >= 2)
                    with_draft = 0;   /* a draft that keeps missing costs a batched pass a token or two: step */
#endif
                if (stop)
                    break;
                continue;
            }
            st->pos = pos0;   /* no batched pass on this decoder: step from here on */
            with_draft = 0;
        }
        if (dec.step(dec.ctx, (uint32_t)tok, logits, NULL) != 0)
            break;
        tok = argmax(logits, dec.n_vocab);
    }
    if (steps)
        fclose(steps);
    free(rows);
    free(am);
    free(g);
    pn_asr_decoder_close(&dec);
    free(logits);
    return n;
}


/* One pass over prepared 16 kHz audio (at least 0.5 s). */
/* The transcript tag is the model's asr_text token by its own text (<asr_text>): matched as that one id, the rest
 * through the special-aware BPE (which knows only <|...|> names). */
int *pn_asr_text_ids(pn_model *m, const char *s, int *n_out)
{
    const pn_qwen3_asr_model *a = m ? m->asr : NULL;
    *n_out = 0;
    if (!a || !s)
        return NULL;
    tok_list t = { 0 };
    char *tag = a->hp.tok_asr_text ? pn_asr_token_bytes(m->tokenizer, (int)a->hp.tok_asr_text) : NULL;
    size_t tag_n = tag ? strlen(tag) : 0;
    int rc = 0;
    while (rc == 0) {
        const char *at = tag_n ? strstr(s, tag) : NULL;
        size_t len = at ? (size_t)(at - s) : strlen(s);
        char *seg = malloc(len + 1);
        int n = 0, *ids = NULL;
        if (seg) {
            memcpy(seg, s, len);
            seg[len] = 0;
            ids = len ? pn_bpe_encode_specials(m->tokenizer, seg, &n) : NULL;
        }
        rc = !seg || (len && !ids) ? -1 : 0;
        for (int i = 0; rc == 0 && i < n; i++)
            rc = push(&t, (uint32_t)ids[i]);
        free(ids);
        free(seg);
        if (rc != 0 || !at)
            break;
        rc = push(&t, a->hp.tok_asr_text);
        s = at + tag_n;
    }
    free(tag);
    int *out = rc == 0 ? malloc(((size_t)t.n + 1) * sizeof(int)) : NULL;
    for (int i = 0; out && i < t.n; i++)
        out[i] = (int)t.v[i];
    free(t.v);
    if (out)
        *n_out = t.n;
    return out;
}

/* Prefix text after the assistant turn (special tokens recognised, as the reference tokenizer encodes it). */
static int push_prefix(pn_model *m, tok_list *t, const char *prefix)
{
    if (!prefix || !prefix[0])
        return 0;
    int n = 0, rc = 0;
    int *ids = pn_asr_text_ids(m, prefix, &n);
    for (int i = 0; ids && i < n && rc == 0; i++)
        rc = push(t, (uint32_t)ids[i]);
    free(ids);
    return ids ? rc : -1;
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
 * leading rows the cache kept. The mel runs on the calling thread, the encoder through its device hook. 0, or -1. */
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
                     pn_asr_encode_dev(ops, hp, &a->enc, mel, frames, e, n_audio) == 0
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

/* The last pass's raw ids on this thread: the prefix ids it was fed, then the ids it generated. 0, or -1. */
static int keep_ids(const uint32_t *prefix, int n_prefix, const uint32_t *gen, int n_gen)
{
    int need = n_prefix + n_gen;
    if (need > g_ids_cap) {
        int *g = realloc(g_ids, (size_t)need * 2 * sizeof(int));
        if (!g)
            return -1;
        g_ids = g;
        g_ids_cap = need * 2;
    }
    for (int i = 0; i < n_prefix; i++)
        g_ids[i] = (int)prefix[i];
    for (int i = 0; i < n_gen; i++)
        g_ids[n_prefix + i] = (int)gen[i];
    g_n_ids = need;
    return 0;
}

#ifdef USE_CUDA
typedef struct {
    pn_model *model;
    int *resident;
    long *handbacks;
    uint64_t *bytes;
} kv_stats_call;

static int kv_stats_fn(void *arg)
{
    kv_stats_call *k = arg;
    pn_llama_cuda_kv_stats(k->model, k->resident, k->handbacks, k->bytes);
    return 0;
}
#endif

static int transcribe_piece(pn_model *model, pn_state *state, const pn_qwen3_asr_model *a, const float *x, size_t m,
                            const pn_asr_opts *opts, const char *prefix, pn_asr_cache *cache, const int *draft,
                            int nd, int check, pn_asr_delta_fn on_delta, void *user, pn_asr_result *out, char **raw_out)
{
    char *full = NULL;
    uint32_t *gen = NULL;
    const pn_asr_hparams *hp = &a->hp;
    const float *emb = NULL;
    float *own = NULL;
    tok_list t = { 0 };
    raw_text raw = { calloc(1, 1), 0, 1, 0, opts && opts->language && opts->language[0] };
    int rc = -1, n_audio = 0, audio_at = 0, stable = 0;
    double t0 = now_s();
    g_drafted = 0;
    g_greedy = -1;
    pn_asr_encode_dev_take();
    if (!raw.raw || features(a, x, m, cache, &emb, &own, &n_audio, &stable) != 0 ||
        model->config.n_embd != hp->out_dim)
        goto out;
    dump_stage("enc_out.f32", emb, (size_t)n_audio * (size_t)hp->out_dim);
    out->encode_s = now_s() - t0;
    double enc_dev_s = pn_asr_encode_dev_take();
    if (build_prompt(model, hp, n_audio, opts, &t, &audio_at) != 0)
        goto out;
    int head_n = t.n;   /* the prompt before the prefix */
    if (push_prefix(model, &t, prefix) != 0)
        goto out;
    int np = t.n - head_n;   /* a draft reads from the prefix on: past the bytes the prefix's ids read */
    if (draft && np > 0) {
        int at = pn_asr_draft_after_prefix(model, draft, nd, t.v + head_n, np);
        draft = at >= 0 ? draft + at : NULL;
        nd = at >= 0 ? nd - at : 0;
    }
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
    int drafted = 0, agreed = -1, n_check = check && cache && prefix && prefix[0] ? t.n - head_n : 0;
    if (!(gen = malloc((size_t)max_new * sizeof(uint32_t))))
        goto out;
    out->n_tokens = decode(model, state, hp, &t, audio_at, n_audio, emb, keep, max_new, on_delta, user, &raw, draft,
                           nd, t.n - head_n, n_check > 0, gen, &out->prefill_s, &drafted, &agreed);
    g_greedy = t.n == head_n ? 1 : n_check == 0 || agreed < 0 ? -1 : agreed == n_check;   /* no prefix: greedy */
    out->decode_s = now_s() - t1 - out->prefill_s;
    g_drafted = drafted;
    if (getenv("PN_ASR_TRACE"))   /* where a pass's time goes (live passes and the finish alike) */
        pn_logf("qwen3-asr pass: audio %.2f s, %d audio rows (%d kept), prompt %d rows, prefill %d rows %.0f ms, "
                "encode %.0f ms (encoder %.0f), prefix %d of %d greedy, %d tokens (%d of %d drafted, %d more passes) %.0f ms "
                "(%.1f ms/token)\n",
                (double)m / hp->sample_rate, n_audio, stable, t.n, t.n - keep, 1e3 * out->prefill_s,
                1e3 * out->encode_s, 1e3 * enc_dev_s, agreed, n_check, out->n_tokens, drafted, nd, g_vpasses,
                1e3 * out->decode_s, out->n_tokens > 0 ? 1e3 * out->decode_s / out->n_tokens : 0.0);
    /* the pass's die time op by op (llama_cuda_prof.h); in a round the round's trace line has it (asr_gang.c) */
    if (getenv("PN_ASR_TRACE") && pn_cuda_prof_on() && !pn_asr_device_hook_get()) {
        double pms[PF_N];
        long pn[PF_N];
        char line[768];
        pn_cuda_prof_take(pms, pn);
        pn_cuda_prof_format(pms, pn, line, (int)sizeof line);
        pn_logf("qwen3-asr prof: %s\n", line);
    }
#ifdef USE_CUDA
    if (getenv("PN_ASR_TRACE") && model->forward == pn_llama_forward_cuda) {   /* the sessions' KV on the die */
        int resident = 0;
        long handbacks = 0;
        uint64_t kv_bytes = 0;
        kv_stats_call k = { model, &resident, &handbacks, &kv_bytes };
        pn_asr_device_run(kv_stats_fn, &k);
        pn_logf("qwen3-asr die kv: %d resident, %.1f MB, %ld hand-backs\n", resident, (double)kv_bytes / 1e6,
                handbacks);
    }
#endif
    if (out->n_tokens < 0 || (cache && pn_asr_cache_decoded(cache, state, t.v, audio_at, n_audio) != 0))
        goto out;
    if (keep_ids(t.v + head_n, t.n - head_n, gen, out->n_tokens) != 0)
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
    free(gen);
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
        if (snprintf(all->language + l, sizeof(all->language) - l, "%s%s", l ? "," : "", p->language) >=
            (int)(sizeof(all->language) - l))
            all->language[l] = '\0';   /* no room: the list keeps whole languages only */
    }
    all->no_speech = (first || all->no_speech) && p->no_speech;
    all->n_tokens += p->n_tokens;
    all->encode_s += p->encode_s;
    all->prefill_s += p->prefill_s;
    all->decode_s += p->decode_s;
    return 0;
}

/* pn_asr_transcribe, and the live finish (pn_asr_finish): with `cache` and a one-piece clip the pass reuses the
 * cache's rows and checks the draft (token ids) as decode()'s. */
static int transcribe_all(pn_model *model, pn_state *state, const float *pcm, size_t n, int sample_rate,
                          const pn_asr_opts *opts, pn_asr_delta_fn on_delta, void *user, pn_asr_cache *cache,
                          const int *draft, int nd, pn_asr_result *out)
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
            rc = transcribe_piece(model, state, a, piece, len, opts, NULL, k == 1 ? cache : NULL, k == 1 ? draft : NULL,
                                  k == 1 ? nd : 0, 0, on_delta, user, &p, NULL) ||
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

int pn_asr_transcribe(pn_model *model, pn_state *state, const float *pcm, size_t n, int sample_rate,
                      const pn_asr_opts *opts, pn_asr_delta_fn on_delta, void *user, pn_asr_result *out)
{
    return transcribe_all(model, state, pcm, n, sample_rate, opts, on_delta, user, NULL, NULL, 0, out);
}

int pn_asr_finish(pn_model *model, pn_state *state, const float *pcm, size_t n, int sample_rate,
                  const pn_asr_opts *opts, pn_asr_cache *cache, const int *draft, int nd, pn_asr_result *out)
{
    return transcribe_all(model, state, pcm, n, sample_rate, opts, NULL, NULL, cache, draft, nd, out);
}

int pn_asr_prime(pn_model *model, pn_state *state, const float *pcm16k, size_t n, const pn_asr_opts *opts,
                 pn_asr_cache *cache, int windows)
{
    const pn_qwen3_asr_model *a = model ? model->asr : NULL;
    if (!a || !state || !pcm16k || !cache || windows < 1)
        return -1;
    const pn_asr_hparams *hp = &a->hp;
    int per = PN_ASR_CHUNK_TOKENS * (hp->window_frames / hp->chunk_frames), rows = windows * per;
    const float *emb = NULL;
    float *own = NULL, *logits = NULL;
    int n_audio = 0, stable = 0, audio_at = 0, rc = -1;
    tok_list t = { 0 };
    pn_asr_decoder dec = { 0 };
    if (features(a, pcm16k, n, cache, &emb, &own, &n_audio, &stable) != 0 || n_audio < rows ||
        build_prompt(model, hp, rows, opts, &t, &audio_at) != 0)
        goto out;
    int end = audio_at + rows, keep = pn_asr_cache_keep(cache, state, t.v, audio_at, stable);
    keep = keep < end ? keep : end;
    state->asr_tag = 0;   /* tagged again once the rows are in */
    if (keep == end) {
        state->pos = end;
    } else {
        unsigned char *use = calloc((size_t)end, 1);
        logits = malloc((size_t)model->config.n_vocab * sizeof(float));
        if (!use || !logits || pn_asr_decoder_cpu(&dec, model, state) != 0) {
            free(use);
            goto out;
        }
        memset(use + audio_at, 1, (size_t)rows);
        int skip = keep > audio_at ? keep - audio_at : 0;
        if (keep > 0)
            state->pos = keep;
        int ok = (keep > 0 || dec.reset(dec.ctx) == 0) &&
                 dec.prefill(dec.ctx, t.v + keep, emb + (size_t)skip * (size_t)dec.d_model, use + keep, end - keep,
                             logits, NULL) == 0;
        free(use);
        pn_asr_decoder_close(&dec);
        if (!ok)
            goto out;
    }
    if (getenv("PN_ASR_TRACE"))
        pn_logf("qwen3-asr prime: %d windows, %d rows kept, %d prefilled\n", windows, keep, end - keep);
    rc = pn_asr_cache_decoded(cache, state, t.v, audio_at, rows);
out:
    free(logits);
    free(own);
    free(t.v);
    return rc;
}

int pn_asr_last_verify_passes(void)
{
    return g_vpasses;
}

int pn_asr_last_drafted(void)
{
    return g_drafted;
}

int pn_asr_last_greedy(void)
{
    return g_greedy;
}

const int *pn_asr_last_ids(int *n)
{
    *n = g_n_ids;
    return g_ids;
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
    return pn_asr_pass_draft(model, state, pcm16k, n, opts, prefix, cache, NULL, 0, 1, out, raw);
}

int pn_asr_pass_draft(pn_model *model, pn_state *state, const float *pcm16k, size_t n, const pn_asr_opts *opts,
                      const char *prefix, pn_asr_cache *cache, const int *draft, int nd, int check,
                      pn_asr_result *out, char **raw)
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
    int rc = transcribe_piece(model, state, a, x, len, opts, prefix, cache, draft, nd, check, NULL, NULL, out, raw);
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
