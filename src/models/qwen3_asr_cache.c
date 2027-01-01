/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_cache.c
 * @brief  The live re-decode cache (qwen3_asr_cache.h).
 *
 * Frame t's STFT reads samples [t * hop - n_fft / 2, t * hop + n_fft / 2), reflected past the ends, so it changes
 * only when a sample from the first changed one d onward (or past the old end) falls in it: frames from
 * t0 = ceil((d + 1 - n_fft / 2) / hop) are recomputed (pn_log_mel_raw from t0), the rest kept. The clamp floor is
 * the whole clip's largest raw value - 8, so a whole window's clamped mel is unchanged when its floor is, or when
 * none of its raw values lies under the larger of the two floors. The kept windows are a prefix; the encoder runs
 * from the first window that is not kept (its windows are independent and its position embedding is per chunk).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "qwen3_asr_cache.h"

#include <stdlib.h>
#include <string.h>

#include "../audio/log_mel.h"
#include "../core/engine.h"

struct pn_asr_cache {
    uint64_t tag;             /* this cache's value of pn_state.asr_tag */
    float *x;                 /* the previous call's samples */
    size_t n, x_cap;
    float *raw;               /* raw log-mel, frame-major [frames][n_mels] */
    float *fmax;              /* per frame: its largest raw value */
    size_t frames, f_cap;
    int n_mels;
    float *emb;               /* the previous call's rows, whole windows first */
    size_t emb_cap;           /* floats */
    int n_audio;
    float *wmin, *wfloor;     /* per whole window: its smallest raw value; the floor it was encoded at */
    size_t n_win, w_cap;
    uint32_t *head;           /* the last decode's prompt before the audio */
    size_t head_cap;
    int n_head, dec_audio;    /* its length; the audio rows that decode put in the state */
    int kept;                 /* the last pn_asr_cache_keep */
};

static uint64_t g_next_tag;

static uint64_t new_tag(void)
{
    return __atomic_add_fetch(&g_next_tag, 1, __ATOMIC_RELAXED);
}

/* *p holds at least need elements of elem bytes. 0, or -1. */
static int grow(void **p, size_t *cap, size_t need, size_t elem)
{
    if (need <= *cap)
        return 0;
    void *g = realloc(*p, need * 2 * elem);
    if (!g)
        return -1;
    *p = g;
    *cap = need * 2;
    return 0;
}

pn_asr_cache *pn_asr_cache_new(void)
{
    pn_asr_cache *c = calloc(1, sizeof(*c));
    if (c)
        c->tag = new_tag();
    return c;
}

void pn_asr_cache_clear(pn_asr_cache *c)
{
    if (!c)
        return;
    c->tag = new_tag();
    c->n = 0;
    c->frames = 0;
    c->n_audio = 0;
    c->n_win = 0;
    c->n_head = 0;
    c->dec_audio = 0;
}

void pn_asr_cache_free(pn_asr_cache *c)
{
    if (!c)
        return;
    free(c->x);
    free(c->raw);
    free(c->fmax);
    free(c->emb);
    free(c->wmin);
    free(c->wfloor);
    free(c->head);
    free(c);
}

/* The first sample at which x and the kept samples differ (bitwise), or the shorter length. */
static size_t first_change(const pn_asr_cache *c, const float *x, size_t n)
{
    size_t common = n < c->n ? n : c->n, d = 0;
    const size_t block = 4096;
    while (d + block <= common && memcmp(x + d, c->x + d, block * sizeof(float)) == 0)
        d += block;
    while (d < common && memcmp(x + d, c->x + d, sizeof(float)) == 0)
        d++;
    return d;
}

/* Raw frames t0 .. frames - 1 of x into the cache (frame-major), with their maxima. 0, or -1. */
static int update_raw(pn_asr_cache *c, const pn_asr_hparams *hp, const float *x, size_t n, size_t t0, size_t frames)
{
    size_t nm = (size_t)hp->n_mels, out_n = frames - t0;
    if (grow((void **)&c->raw, &c->f_cap, frames * nm, sizeof(float)) != 0)
        return -1;
    size_t fcap = c->f_cap / nm;
    float *fm = realloc(c->fmax, fcap * sizeof(float));
    if (!fm)
        return -1;
    c->fmax = fm;
    if (out_n == 0)
        return 0;
    float *tmp = malloc(out_n * nm * sizeof(float));
    if (!tmp || pn_log_mel_raw(x, n, hp->sample_rate, hp->n_fft, hp->hop, hp->n_mels, t0, tmp) != 0) {
        free(tmp);
        return -1;
    }
    for (size_t t = 0; t < out_n; t++) {
        float hi = -1e30f;
        for (size_t m = 0; m < nm; m++) {
            float v = tmp[m * out_n + t];
            c->raw[(t0 + t) * nm + m] = v;
            hi = v > hi ? v : hi;
        }
        c->fmax[t0 + t] = hi;
    }
    free(tmp);
    return 0;
}

int pn_asr_cache_encode(pn_asr_cache *c, const pn_asr_ops *ops, const pn_asr_hparams *hp,
                        const pn_asr_encoder_weights *w, const float *x, size_t n, const float **emb, int *n_audio,
                        int *stable)
{
    if (!c || !ops || !hp || !w || !x)
        return -1;
    size_t half = (size_t)hp->n_fft / 2, hop = (size_t)hp->hop, frames = pn_log_mel_frames(n, hp->hop);
    size_t nm = (size_t)hp->n_mels, win_f = (size_t)hp->window_frames, od = (size_t)hp->out_dim;
    size_t per = (size_t)PN_ASR_CHUNK_TOKENS * (win_f / (size_t)hp->chunk_frames);
    float *mel = NULL;
    if (frames == 0 || n <= half || win_f == 0 || per == 0)
        goto fail;
    if (c->n_mels != hp->n_mels) {
        pn_asr_cache_clear(c);
        c->n_mels = hp->n_mels;
    }
    size_t d = first_change(c, x, n);
    size_t t0 = d + 1 > half ? (d + 1 - half + hop - 1) / hop : 0;
    t0 = t0 < c->frames ? t0 : c->frames;
    t0 = t0 < frames ? t0 : frames;
    if (update_raw(c, hp, x, n, t0, frames) != 0)
        goto fail;
    c->frames = frames;
    float mx = -1e30f;
    for (size_t t = 0; t < frames; t++)
        mx = c->fmax[t] > mx ? c->fmax[t] : mx;
    float floor = pn_log_mel_floor(mx);

    size_t whole = frames / win_f, k0 = 0;
    while (k0 < c->n_win && k0 < whole && (k0 + 1) * win_f <= t0 &&
           (c->wfloor[k0] == floor || c->wmin[k0] >= (c->wfloor[k0] > floor ? c->wfloor[k0] : floor)))
        k0++;

    size_t fs = frames - k0 * win_f, chunks = (frames + (size_t)hp->chunk_frames - 1) / (size_t)hp->chunk_frames;
    if (grow((void **)&c->emb, &c->emb_cap, chunks * PN_ASR_CHUNK_TOKENS * od, sizeof(float)) != 0 ||
        grow((void **)&c->wmin, &c->w_cap, whole + 1, sizeof(float)) != 0)
        goto fail;
    float *wf = realloc(c->wfloor, c->w_cap * sizeof(float));
    if (!wf)
        goto fail;
    c->wfloor = wf;
    mel = malloc(nm * fs * sizeof(float));
    if (!mel)
        goto fail;
    for (size_t m = 0; m < nm; m++)
        for (size_t t = 0; t < fs; t++)
            mel[m * fs + t] = pn_log_mel_scale(c->raw[(k0 * win_f + t) * nm + m], floor);
    int ns = 0;
    if (pn_asr_encode_dev(ops, hp, w, mel, (int)fs, c->emb + k0 * per * od, &ns) != 0)
        goto fail;
    free(mel);
    mel = NULL;
    c->n_audio = (int)(k0 * per) + ns;
    for (size_t k = k0; k < whole; k++) {
        float lo = 1e30f;
        for (size_t i = k * win_f * nm; i < (k + 1) * win_f * nm; i++)
            lo = c->raw[i] < lo ? c->raw[i] : lo;
        c->wmin[k] = lo;
        c->wfloor[k] = floor;
    }
    c->n_win = whole;
    if (grow((void **)&c->x, &c->x_cap, n, sizeof(float)) != 0)
        goto fail;
    memcpy(c->x + d, x + d, (n - d) * sizeof(float));
    c->n = n;
    *emb = c->emb;
    *n_audio = c->n_audio;
    *stable = (int)(k0 * per);
    return 0;
fail:
    free(mel);
    pn_asr_cache_clear(c);
    return -1;
}

int pn_asr_cache_keep(pn_asr_cache *c, const pn_state *st, const uint32_t *tokens, int audio_at, int stable)
{
    if (!c)
        return 0;
    c->kept = 0;
#if defined(PN_ASR_CACHE_RED) && PN_ASR_CACHE_RED == 1   /* red: trust that the state still holds this cache's rows */
    int theirs = 0;
#else
    int theirs = st && st->asr_tag != c->tag;   /* another decode ran on the state since */
#endif
    if (!st || !tokens || audio_at <= 0 || theirs || c->n_head != audio_at ||
        memcmp(c->head, tokens, (size_t)audio_at * sizeof(uint32_t)) != 0)
        return 0;
    int k = audio_at + (stable < c->dec_audio ? stable : c->dec_audio);
    c->kept = k <= st->pos ? k : 0;
    return c->kept;
}

int pn_asr_cache_kept(const pn_asr_cache *c)
{
    return c ? c->kept : 0;
}

int pn_asr_cache_decoded(pn_asr_cache *c, pn_state *st, const uint32_t *tokens, int audio_at, int n_audio)
{
    if (!c || !st || !tokens || audio_at <= 0 ||
        grow((void **)&c->head, &c->head_cap, (size_t)audio_at, sizeof(uint32_t)) != 0)
        return -1;
    memcpy(c->head, tokens, (size_t)audio_at * sizeof(uint32_t));
    c->n_head = audio_at;
    c->dec_audio = n_audio;
    st->asr_tag = c->tag;
    return 0;
}
