/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_lm.c
 * @brief  The ACE-Step LM planner on the CPU (see acestep_lm.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif

#include "acestep_lm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../core/pn_log.h"
#include "llama.h"
#include "llama_view.h"

#define N_ROWS2 (1 + PN_ACE_LM_CODES_ALLOWED)  /* the codes phase's head rows: the end, then the codes */
#define PN_ACE_NEG (-1e30f)                    /* a masked logit (finite: the tests build with fast-math) */

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* A phase's time: the prompts' rows and prefill, each generated token's forwards (per row), the rest (head picks,
 * CFG, mask, sampling) per token. */
static void lm_time(const char *phase, int n, int n_rows, double all, double prefill, double fwd, long hb)
{
    const int k = n > 0 ? n : 1;
    pn_logf("acestep lm: %s %d tokens in %.1f s: prompts %.1f s, forward %.1f ms per row, head + sample %.1f ms "
            "per token, %ld KV hand-backs\n", phase, n, all, prefill, 1e3 * fwd / k / n_rows,
            1e3 * (all - prefill - fwd) / k, hb);
}

/* Sequences the die's KV handed back to a host ring so far (0 off a die). */
/* The accelerator's head over the codes' rows only (on) or every row (off): the codes phase reads no other. */
static void codes_head(pn_ace_lm *lm, int on)
{
#ifdef USE_CUDA
    const int row0 = on ? PN_ACE_TOK_CODE0 : 0, n = on ? PN_ACE_LM_CODES_ALLOWED : 0;
    if (lm->on_die && pn_llama_cuda_head_rows(lm->model, row0, n) == 0)
        lm->codes_head = on;
#else
    (void)lm, (void)on;
#endif
}

/* FNV-1a of ids[n]: a phase's tokens in one word, to tell two runs apart in the log. */
static uint32_t ids_hash(const int *ids, int n)
{
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++)
        for (int b = 0; b < 4; b++)
            h = (h ^ (uint32_t)((unsigned)ids[i] >> (8 * b) & 0xffu)) * 16777619u;
    return h;
}

static long handbacks(const pn_ace_lm *lm)
{
    long hb = 0;
#ifdef USE_CUDA
    if (lm->on_die)
        pn_llama_cuda_kv_stats(lm->model, NULL, &hb, NULL);
#else
    (void)lm;
#endif
    return hb;
}

void pn_ace_lm_defaults(pn_ace_lm_opts *o)
{
    memset(o, 0, sizeof(*o));
    o->temperature = 0.85f;
    o->top_p = 0.9f;
    o->cfg = 2.0f;
    o->use_cot_caption = 1;
    o->use_fsm = 1;
}

int pn_ace_lm_load(pn_ace_lm *lm, pn_gguf_file *f, int max_seq, pn_llama_view_format fmt)
{
    return pn_ace_lm_load_ex(lm, f, max_seq, fmt, NULL);
}

int pn_ace_lm_load_ex(pn_ace_lm *lm, pn_gguf_file *f, int max_seq, pn_llama_view_format fmt,
                      int (*attach)(pn_model *))
{
    memset(lm, 0, sizeof(*lm));
    const char *arch = pn_gguf_get_str(f, "general.architecture");
    lm->hidden = (int)pn_gguf_get_u32(f, "qwen3.embedding_length", 0);
    lm->max_seq = max_seq;
    const pn_gguf_tensor_info *ti = pn_gguf_find_tensor(f, "token_embd.weight");
    if (!arch || strcmp(arch, "qwen3") != 0 || lm->hidden <= 0 || max_seq <= 0 || !ti || ti->n_dims != 2 ||
        (int)ti->dims[0] != lm->hidden || (ti->type != GGUF_QUANT_BF16 && ti->type != GGUF_QUANT_F32) ||
        pn_gguf_find_tensor(f, "output.weight")) {
        pn_logf("acestep lm: not a qwen3 LM GGUF with a tied BF16 / F32 head\n");
        return -1;
    }
    lm->vocab = (int)ti->dims[1];
    lm->head_ti = ti;
    lm->head = pn_gguf_tensor_data(f, "token_embd.weight");
    lm->tok = lm->head ? pn_tokenizer_from_gguf(f) : NULL;
    if (!lm->tok || lm->vocab < PN_ACE_TOK_CODE0 + PN_ACE_LM_CODES_ALLOWED) {
        pn_logf("acestep lm: no tokenizer, or a vocabulary without the audio codes\n");
        pn_ace_lm_free(lm);
        return -1;
    }
    const pn_llama_view_opts o = { .key_prefix = "qwen3.", .arch = "qwen3", .format = fmt, .context_length = max_seq,
                                   .lazy = attach != NULL };
    lm->model = pn_llama_view_model(pn_llama_view(f, &o), PN_ARCH_QWEN3);
    if (!lm->model || lm->model->config.n_embd != lm->hidden || lm->model->config.n_vocab != lm->vocab) {
        pn_logf("acestep lm: the LM does not load as Qwen3\n");
        pn_ace_lm_free(lm);
        return -1;
    }
    if (attach && attach(lm->model) != 0) {
        pn_logf("acestep lm: the LM did not move to the accelerator\n");
        pn_ace_lm_free(lm);
        return -1;
    }
    lm->on_die = attach != NULL;
    return 0;
}

void pn_ace_lm_free(pn_ace_lm *lm)
{
    if (lm->model)
        pn_model_free(lm->model);
    if (lm->tok)
        ft_free(lm->tok);
    memset(lm, 0, sizeof(*lm));
}

void pn_ace_lm_head(const pn_ace_lm *lm, const float *h, const int *rows, int n_rows, float *out)
{
    const int H = lm->hidden;
    for (int i = 0; i < n_rows; i++) {
        const size_t r = (size_t)(rows ? rows[i] : i);
        float acc[4] = { 0, 0, 0, 0 };
        if (lm->head_ti->type == GGUF_QUANT_BF16) {
            const uint16_t *w = (const uint16_t *)lm->head + r * (size_t)H;
            for (int j = 0; j < H; j++) {
                const uint32_t u = (uint32_t)w[j] << 16;
                float x;
                memcpy(&x, &u, sizeof(x));
                acc[j & 3] += x * h[j];
            }
        } else {
            const float *w = (const float *)lm->head + r * (size_t)H;
            for (int j = 0; j < H; j++)
                acc[j & 3] += w[j] * h[j];
        }
        out[i] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
}

/* On an accelerator: ids[n] through the forward (one batched prefill, else token by token), the last position's
 * full-vocabulary logits (the accelerator's head) into lg. 0 or -1. */
static int feed_die(pn_ace_lm *lm, pn_state *st, const uint32_t *u, int n, float *lg)
{
    pn_model *m = lm->model;
    tm_tensor *t = n > 1 ? pn_llama_prefill(m, u, NULL, n, st) : NULL;
    for (int i = 0; !t && i < n; i++) {   /* the per-token path when the batched one declines */
        tm_tensor *r = m->forward(m, u[i], st);
        if (!r)
            break;
        if (i + 1 < n)
            tm_free(r);
        else
            t = r;
    }
    const int64_t want = lm->codes_head ? PN_ACE_LM_CODES_ALLOWED : lm->vocab;
    const int ok = t && t->shape[0] == want;
    if (ok)
        memcpy(lg, t->data, sizeof(float) * (size_t)want);
    if (t)
        tm_free(t);
    return ok ? 0 : -1;
}

/* Feed ids[n] into the row's state: on the CPU the last position's final-normed hidden into h, on an accelerator
 * its logits into lg (lm->vocab floats). 0 or -1. */
static int feed(pn_ace_lm *lm, pn_state *st, const int *ids, int n, float *h, float *lg)
{
    if (!st || n <= 0 || st->pos + n > lm->max_seq)
        return -1;
    uint32_t *u = malloc(sizeof(*u) * (size_t)n);
    if (!u)
        return -1;
    for (int i = 0; i < n; i++)
        u[i] = (uint32_t)ids[i];
    const int rc = lm->on_die ? feed_die(lm, st, u, n, lg) : pn_llama_last_hidden(lm->model, u, n, st, h);
    free(u);
    return rc;
}

/* The head's rows[n_rows] (NULL: every row) of the last fed position: the CPU head over h, or a pick of the
 * accelerator's logits lg. */
static void head_rows(const pn_ace_lm *lm, const float *h, const float *lg, const int *rows, int n_rows, float *out)
{
    if (!lm->on_die) {
        pn_ace_lm_head(lm, h, rows, n_rows, out);
        return;
    }
    for (int i = 0; i < n_rows; i++) {
        const int r = rows ? rows[i] : i;
        out[i] = !lm->codes_head ? lg[r]
               : r >= PN_ACE_TOK_CODE0 && r < PN_ACE_TOK_CODE0 + PN_ACE_LM_CODES_ALLOWED ? lg[r - PN_ACE_TOK_CODE0]
                                                                                        : PN_ACE_NEG;
    }
}

int pn_ace_lm_prompt_logits(pn_ace_lm *lm, const int *ids, int n, float *logits)
{
    pn_state *st = pn_state_new(lm->model);
    float *h = malloc(sizeof(float) * (size_t)lm->hidden);
    const int rc = h && feed(lm, st, ids, n, h, logits) == 0 ? 0 : -1;
    if (!rc && !lm->on_die)
        pn_ace_lm_head(lm, h, NULL, lm->vocab, logits);
    free(h);
    if (st)
        pn_state_free(st);
    return rc;
}

/* ---- sampling ---------------------------------------------------------------------------------------------- */

static uint64_t rng_next(pn_ace_rng *r)
{
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ull);  /* splitmix64 */
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

void pn_ace_rng_seed(pn_ace_rng *r, uint64_t seed) { r->s = seed; }

typedef struct {
    int id;
    float p;
} tok_p;

static int by_p_desc(const void *a, const void *b)
{
    const float x = ((const tok_p *)a)->p, y = ((const tok_p *)b)->p;
    if (x != y)
        return x < y ? 1 : -1;
    return ((const tok_p *)a)->id - ((const tok_p *)b)->id;  /* ties in a fixed order */
}

#define NUC_BUCKETS 64   /* s[i].p by binary exponent: bucket b holds p in [2^-(b+1), 2^-b) */

static int nuc_bucket(float p)
{
    if (!(p > 0.0f))
        return NUC_BUCKETS - 1;
    const int b = -ilogbf(p) - 1;
    return b < 0 ? 0 : b >= NUC_BUCKETS ? NUC_BUCKETS - 1 : b;
}

/* Sorted s[n]: each token after the running sum (in this order, as a full sort sums it) reaches top_p masked in lg.
 * Returns the sum. */
static float mark_past(const tok_p *s, int n, float top_p, float *lg)
{
    float cum = 0.0f;
    for (int i = 0; i < n; i++) {
        if (i > 0 && cum >= top_p)
            lg[s[i].id] = PN_ACE_NEG;
        cum += s[i].p;
    }
    return cum;
}

static int nuc_sort_all;

void pn_ace_lm_sample_sort_all(int on) { nuc_sort_all = on != 0; }

static uint32_t desc_key(float p)   /* p >= 0: its bits rise with it, so their complement falls */
{
    uint32_t u;
    memcpy(&u, &p, sizeof(u));
    return ~u;
}

/* s[n], ids ascending, into by_p_desc's order (p descending, ids ascending on ties): a stable radix sort on the
 * float bits, a byte a pass through tmp[n] (the sort-all arm, the tests' reference, keeps qsort). */
static void sort_desc(tok_p *s, int n, tok_p *tmp)
{
    if (nuc_sort_all || !tmp) {
        qsort(s, (size_t)n, sizeof(*s), by_p_desc);
        return;
    }
    tok_p *src = s, *dst = tmp;
#if defined(PN_ACE_LM_RED) && PN_ACE_LM_RED == 2
    for (int shift = 0; shift < 24; shift += 8) {   /* red: the top byte not sorted */
#else
    for (int shift = 0; shift < 32; shift += 8) {
#endif
        int count[257] = { 0 };
        for (int i = 0; i < n; i++)
            count[(desc_key(src[i].p) >> shift & 255u) + 1]++;
        for (int b = 0; b < 256; b++)
            count[b + 1] += count[b];
        for (int i = 0; i < n; i++)
            dst[count[desc_key(src[i].p) >> shift & 255u]++] = src[i];
        tok_p *t = src;
        src = dst, dst = t;
    }
    if (src != s)
        memcpy(s, src, sizeof(*s) * (size_t)n);
}

/* Every token of s[K] (ids ascending) past the top_p nucleus (p descending, ids ascending on ties, the first always
 * kept) set to PN_ACE_NEG in lg, as a sort of all K would: only the buckets whose mass reaches top_p are sorted, and
 * the rest go only when the sorted part's own sum (in the order a full sort sums it) reaches top_p; else all K are
 * sorted. */
static void nucleus(tok_p *s, int K, float top_p, float *lg)
{
    double mass[NUC_BUCKETS] = { 0 };
    for (int i = 0; i < K; i++)
        mass[nuc_bucket(s[i].p)] += s[i].p;
    int B = nuc_sort_all ? NUC_BUCKETS - 1 : 0;
    for (double m = mass[0]; !nuc_sort_all && B + 1 < NUC_BUCKETS && m < (double)top_p + 1e-3; m += mass[++B])
        ;
    tok_p *w = malloc(sizeof(*w) * 2 * (size_t)K);   /* the sorted part, then the sort's scratch */
    if (!w) {
        qsort(s, (size_t)K, sizeof(*s), by_p_desc);
        mark_past(s, K, top_p, lg);
        return;
    }
    int K1 = 0;
    for (int i = 0; i < K; i++)   /* in order: ids ascending */
        if (nuc_bucket(s[i].p) <= B)
            w[K1++] = s[i];
    sort_desc(w, K1, w + K);
    const float cum = mark_past(w, K1, top_p, lg);
    if (cum < top_p && K1 < K) {   /* rounding left the nucleus past the sorted part (nothing marked): all of them */
        sort_desc(s, K, w);
        mark_past(s, K, top_p, lg);
    } else {
#if !defined(PN_ACE_LM_RED) || PN_ACE_LM_RED != 1   /* red: the tokens past the sorted buckets kept */
        for (int i = 0; i < K; i++)
            if (nuc_bucket(s[i].p) > B)
                lg[s[i].id] = PN_ACE_NEG;
#endif
    }
    free(w);
}

static int cmp_desc(const void *a, const void *b)
{
    const float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

int pn_ace_lm_sample(float *lg, int V, float temperature, float top_p, int top_k, pn_ace_rng *r)
{
    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; i++)
            if (lg[i] > lg[best])
                best = i;
        return best;
    }
    const float it = 1.0f / temperature;
    for (int i = 0; i < V; i++)
        lg[i] *= it;
    if (top_k > 0 && top_k < V) {
        float *t = malloc(sizeof(float) * (size_t)V);
        if (t) {
            memcpy(t, lg, sizeof(float) * (size_t)V);
            qsort(t, (size_t)V, sizeof(float), cmp_desc);
            const float thr = t[top_k - 1];
            for (int i = 0; i < V; i++)
                if (lg[i] < thr)
                    lg[i] = PN_ACE_NEG;
            free(t);
        }
    }
    float mx = PN_ACE_NEG;
    for (int i = 0; i < V; i++)
        mx = lg[i] > mx ? lg[i] : mx;
    float *e = NULL;   /* exp(lg - mx) once a token: the probabilities, then the kept tokens' weights */
    if (top_p > 0.0f && top_p < 1.0f) {
        /* full-vocabulary probabilities; only tokens within 16 of the max are sorted (the rest weigh < 1e-7 each) */
        e = malloc(sizeof(float) * (size_t)V);
        tok_p *s = e ? malloc(sizeof(*s) * (size_t)V) : NULL;
        float sum = 0.0f;
        for (int i = 0; s && i < V; i++) {
            e[i] = expf(lg[i] - mx);
            sum += e[i];
        }
        int K = 0;
        for (int i = 0; s && i < V; i++) {
            if (lg[i] >= mx - 16.0f)
                s[K++] = (tok_p){ i, e[i] / sum };
            else
                lg[i] = PN_ACE_NEG;
        }
        if (s)
            nucleus(s, K, top_p, lg);
        else
            free(e), e = NULL;
        free(s);
    }
    float sum = 0.0f;
    for (int i = 0; i < V; i++) {   /* a masked token weighs exactly 0 (its exp underflows): no exp for it */
        lg[i] = lg[i] == PN_ACE_NEG ? 0.0f : e ? e[i] : expf(lg[i] - mx);
        sum += lg[i];
    }
    free(e);
    const float u = (float)((double)(rng_next(r) >> 40) * (1.0 / 16777216.0)) * sum;
    float acc = 0.0f;
    int last = 0;
    for (int i = 0; i < V; i++) {
        if (lg[i] <= 0.0f)
            continue;
        last = i;
        acc += lg[i];
        if (acc > u)
            return i;
    }
    return last;
}

/* ---- the two phases ---------------------------------------------------------------------------------------- */

/* Rows state, hidden (CPU) or full logits (accelerator) and the picked logits of one prompt row. */
typedef struct {
    pn_state *st;
    float *h, *full, *lg;
} row_t;

static int row_open(pn_ace_lm *lm, row_t *r, int n_logits)
{
    r->st = pn_state_new(lm->model);
    r->h = malloc(sizeof(float) * (size_t)lm->hidden);
    r->full = lm->on_die ? malloc(sizeof(float) * (size_t)lm->vocab) : NULL;
    r->lg = malloc(sizeof(float) * (size_t)n_logits);
    return r->st && r->h && r->lg && (r->full || !lm->on_die) ? 0 : -1;
}

static void row_close(row_t *r)
{
    if (r->st)
        pn_state_free(r->st);
    free(r->h);
    free(r->full);
    free(r->lg);
    memset(r, 0, sizeof(*r));
}

static int row_feed(pn_ace_lm *lm, row_t *r, const int *ids, int n) { return feed(lm, r->st, ids, n, r->h, r->full); }

/* tok into both CFG rows: on an accelerator one step for both (each weight read once), else each alone. 0 or -1. */
static int pair_feed(pn_ace_lm *lm, row_t *c, row_t *u, int tok, int alone)
{
#ifdef USE_CUDA
    const uint32_t t[2] = { (uint32_t)tok, (uint32_t)tok };
    pn_state *st[2] = { c->st, u->st };
    const int n = lm->codes_head ? PN_ACE_LM_CODES_ALLOWED : lm->vocab;
    if (!alone && lm->on_die && c->st->pos + 1 <= lm->max_seq && u->st->pos + 1 <= lm->max_seq &&
        pn_llama_forward_cuda_pair(lm->model, t, st, c->full, u->full, n) == 0)
        return 0;
#else
    (void)alone;
#endif
    return row_feed(lm, c, &tok, 1) != 0 || row_feed(lm, u, &tok, 1) != 0 ? -1 : 0;
}

static void row_head(const pn_ace_lm *lm, row_t *r, const int *rows, int n_rows)
{
    head_rows(lm, r->h, r->full, rows, n_rows, r->lg);
}

/* Text of generated tokens (think tags as text; chat markers and codes dropped). malloc'd. */
static char *detok(pn_ace_lm *lm, const int *t, int n)
{
    size_t cap = 256, len = 0;
    char *s = malloc(cap);
    for (int i = 0; s && i < n; i++) {
        char *piece = t[i] == PN_ACE_TOK_THINK ? strdup("<think>")
                    : t[i] == PN_ACE_TOK_THINK_END ? strdup("</think>")
                    : t[i] == PN_ACE_TOK_IM_START || t[i] == PN_ACE_TOK_IM_END || t[i] >= PN_ACE_TOK_CODE0
                        ? strdup("")
                        : pn_ace_decode_token(lm->tok, t[i]);
        const size_t k = piece ? strlen(piece) : 0;
        if (len + k + 1 > cap) {
            char *g = realloc(s, (cap = 2 * (len + k + 1)));
            if (!g) {
                free(s), s = NULL;
            } else {
                s = g;
            }
        }
        if (s && k)
            memcpy(s + len, piece, k), len += k;
        free(piece);
    }
    if (s)
        s[len] = 0;
    return s;
}

static int has_all_metas(const pn_ace_lm_meta *m)
{
    return m->bpm > 0 && m->duration_s > 0 && m->keyscale && *m->keyscale && m->timesig && *m->timesig;
}

/* The plan phase: the CoT, fields the user gave injected; the parse fills `meta`. 0, -1 or -2. */
static int plan_cot(pn_ace_lm *lm, pn_ace_lm_meta *meta, const pn_ace_lm_opts *o, int (*cancel)(void *), void *user)
{
    const float cfg = o->use_cot_caption ? 1.0f : o->cfg;  /* CFG bends free text: off while the caption is written */
    int *pc = NULL, *pu = NULL, nc = 0, nu = 0, rc = -1, n_gen = 0;
    const double t0 = now_s();
    const long hb0 = handbacks(lm);
    double tp = 0, tf = 0;
    int *gen = malloc(sizeof(int) * PN_ACE_LM_PLAN_BUDGET);
    row_t c = { 0 }, u = { 0 };
    pn_ace_fsm fsm;
    int fsm_on = 0;
    pn_ace_rng rng;
    pn_ace_rng_seed(&rng, o->seed);
    if (!gen || pn_ace_lm_prompt(lm->tok, meta, PN_ACE_LM_PLAN, &pc, &nc) != 0 || row_open(lm, &c, lm->vocab) != 0 ||
        (cfg > 1.0f && (pn_ace_lm_prompt(lm->tok, meta, PN_ACE_LM_PLAN_UNCOND, &pu, &nu) != 0 ||
                        row_open(lm, &u, lm->vocab) != 0)))
        goto out;
    if (o->use_fsm) {
        if (pn_ace_fsm_init(&fsm, lm->tok, lm->vocab) != 0)
            goto out;
        fsm_on = 1;
        fsm.skip_caption = !o->use_cot_caption;
        char b[32];
        if (meta->bpm > 0)
            snprintf(b, sizeof(b), "%d", meta->bpm), pn_ace_fsm_force(&fsm, PN_ACE_F_BPM, b);
        if (meta->duration_s > 0)
            snprintf(b, sizeof(b), "%d", (int)meta->duration_s), pn_ace_fsm_force(&fsm, PN_ACE_F_DURATION, b);
        if (meta->keyscale && *meta->keyscale)
            pn_ace_fsm_force(&fsm, PN_ACE_F_KEYSCALE, meta->keyscale);
        if (meta->language && *meta->language && strcmp(meta->language, "unknown") != 0)
            pn_ace_fsm_force(&fsm, PN_ACE_F_LANGUAGE, meta->language);
        if (meta->timesig && *meta->timesig)
            pn_ace_fsm_force(&fsm, PN_ACE_F_TIMESIG, meta->timesig);
    }
    if (row_feed(lm, &c, pc, nc) != 0 || (u.st && row_feed(lm, &u, pu, nu) != 0))
        goto out;
    tp = now_s() - t0;   /* the rows, the FSM and the prompts' prefill */
    for (;;) {
        if (cancel && cancel(user)) {
            rc = -2;
            goto out;
        }
        row_head(lm, &c, NULL, lm->vocab);
        if (u.st) {
            row_head(lm, &u, NULL, lm->vocab);
            for (int v = 0; v < lm->vocab; v++)
                c.lg[v] = u.lg[v] + cfg * (c.lg[v] - u.lg[v]);
        }
        if (fsm_on)
            pn_ace_fsm_mask(&fsm, c.lg);
        const int tok = pn_ace_lm_sample(c.lg, lm->vocab, o->temperature, o->top_p, o->top_k, &rng);
        if (tok == PN_ACE_TOK_IM_END)
            break;
        if (fsm_on)
            pn_ace_fsm_update(&fsm, tok);
        gen[n_gen++] = tok;
        if (tok == PN_ACE_TOK_THINK_END || n_gen == PN_ACE_LM_PLAN_BUDGET)
            break;
        const double f0 = now_s();
        if (row_feed(lm, &c, &tok, 1) != 0 || (u.st && row_feed(lm, &u, &tok, 1) != 0))
            goto out;
        tf += now_s() - f0;
    }
    lm_time("CoT", n_gen, u.st ? 2 : 1, now_s() - t0, tp, tf, handbacks(lm) - hb0);
    pn_logf("acestep lm: CoT tokens %08x\n", ids_hash(gen, n_gen));
    char *text = detok(lm, gen, n_gen);
    if (text) {
        if (!pn_ace_lm_parse_cot(text, meta, o->use_cot_caption))
            pn_logf("acestep lm: the CoT gave no bpm or duration\n");
        free(text);
        rc = 0;
    }
out:
    if (fsm_on)
        pn_ace_fsm_free(&fsm);
    row_close(&c);
    row_close(&u);
    free(pc);
    free(pu);
    free(gen);
    return rc;
}

static int *phase2_rows(void)
{
    int *rows = malloc(sizeof(int) * N_ROWS2);
    if (rows) {
        rows[0] = PN_ACE_TOK_IM_END;
        for (int i = 0; i < PN_ACE_LM_CODES_ALLOWED; i++)
            rows[1 + i] = PN_ACE_TOK_CODE0 + i;
    }
    return rows;
}

int pn_ace_lm_plan(pn_ace_lm *lm, pn_ace_lm_meta *meta, const pn_ace_lm_opts *o, int **codes, int *n_codes,
                   int (*cancel)(void *), void *user)
{
    *codes = NULL;
    *n_codes = 0;
    if (!has_all_metas(meta)) {
        const int rc = plan_cot(lm, meta, o, cancel, user);
        if (rc != 0) {
            if (lm->on_die)
                pn_llama_kv_drop(lm->model);
            return rc;
        }
    }
    const int target = (int)(meta->duration_s * PN_ACE_LM_CODES_PER_SECOND);
    int *pc = NULL, *pu = NULL, nc = 0, nu = 0, rc = -1;
    int *rows = phase2_rows(), *out = target > 0 ? malloc(sizeof(int) * (size_t)target) : NULL;
    row_t c = { 0 }, u = { 0 };
    pn_ace_rng rng;
    pn_ace_rng_seed(&rng, o->seed);
    const int use_cfg = o->cfg > 1.0f;
    const char *np = getenv("PN_ACE_LM_NO_PAIR");   /* a measurement arm: each CFG row stepped alone */
    const int alone = o->no_pair || (np && np[0] == '1');
    const double t0 = now_s();
    const long hb0 = handbacks(lm);
    double tp = 0, tf = 0;
    codes_head(lm, !o->full_head);
    if (!rows || !out || pn_ace_lm_prompt(lm->tok, meta, PN_ACE_LM_CODES, &pc, &nc) != 0 ||
        row_open(lm, &c, N_ROWS2) != 0 ||
        (use_cfg && (pn_ace_lm_prompt(lm->tok, meta, PN_ACE_LM_CODES_UNCOND, &pu, &nu) != 0 ||
                     row_open(lm, &u, N_ROWS2) != 0)) ||
        row_feed(lm, &c, pc, nc) != 0 || (use_cfg && row_feed(lm, &u, pu, nu) != 0))
        goto out;
    tp = now_s() - t0;
    for (int i = 0; i < target; i++) {
        if (cancel && cancel(user)) {
            rc = -2;
            goto out;
        }
        row_head(lm, &c, rows, N_ROWS2);
        if (use_cfg) {
            row_head(lm, &u, rows, N_ROWS2);
            for (int v = 0; v < N_ROWS2; v++)
                c.lg[v] = u.lg[v] + o->cfg * (c.lg[v] - u.lg[v]);
        }
        c.lg[0] = PN_ACE_NEG;  /* the end only after int(duration * 5) codes */
        const int k = pn_ace_lm_sample(c.lg, N_ROWS2, o->temperature, o->top_p, o->top_k, &rng);
        out[i] = k > 0 ? k - 1 : 0;
        const int tok = PN_ACE_TOK_CODE0 + out[i];
        const double f0 = now_s();
        if (i + 1 < target && (use_cfg ? pair_feed(lm, &c, &u, tok, alone) : row_feed(lm, &c, &tok, 1)) != 0)
            goto out;
        tf += now_s() - f0;
    }
    lm_time("codes", target, use_cfg ? 2 : 1, now_s() - t0, tp, tf, handbacks(lm) - hb0);
    pn_logf("acestep lm: codes %08x\n", ids_hash(out, target));
    *codes = out;
    *n_codes = target;
    out = NULL;
    rc = 0;
out:
    row_close(&c);
    row_close(&u);
    codes_head(lm, 0);
    if (lm->on_die)   /* the die's room for the DiT and the VAE; the next song's rows allocate their KV again */
        pn_llama_kv_drop(lm->model);
    free(pc);
    free(pu);
    free(rows);
    free(out);
    return rc;
}

int pn_ace_lm_teacher(pn_ace_lm *lm, const pn_ace_lm_meta *meta, const int *codes, int n, float *out)
{
    int *pc = NULL, nc = 0, rc = -1;
    int *rows = phase2_rows();
    row_t c = { 0 };
    if (rows && pn_ace_lm_prompt(lm->tok, meta, PN_ACE_LM_CODES, &pc, &nc) == 0 && row_open(lm, &c, 1) == 0 &&
        row_feed(lm, &c, pc, nc) == 0) {
        rc = 0;
        for (int i = 0; !rc && i <= n; i++) {
            head_rows(lm, c.h, c.full, rows, N_ROWS2, out + (size_t)i * N_ROWS2);
            const int tok = i < n ? PN_ACE_TOK_CODE0 + codes[i] : 0;
            if (i < n && (codes[i] < 0 || codes[i] >= PN_ACE_LM_CODES_ALLOWED || row_feed(lm, &c, &tok, 1) != 0))
                rc = -1;
        }
    }
    row_close(&c);
    free(pc);
    free(rows);
    return rc;
}
