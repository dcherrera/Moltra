/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_talker.c
 * @brief  Qwen3-TTS generation (qwen3tts_talker.h): prompt rows, the talker on the dense decoder table, the code
 *         predictor on the op table, per-frame sampling.
 *
 * @status complete
 * @issues None
 * @todo   None
 */
#include "qwen3tts_talker.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../core/bpe_pretokenize.h"
#include "../core/engine.h"
#include "qwen3_asr.h"
#include "qwen3tts_cp_dev.h"
#include "qwen3tts_model.h"

#define CP_POS (Q3T_CODEBOOKS)   /* positions the code predictor ever holds: 2 prefill rows + 14 steps */

/* ---- growable id / row lists ---------------------------------------------------------------- */

typedef struct {
    int *v;
    int n, cap;
} ids_t;

static int push_id(ids_t *t, int id)
{
    if (t->n == t->cap) {
        int cap = t->cap ? 2 * t->cap : 64;
        int *g = realloc(t->v, sizeof(int) * (size_t)cap);
        if (!g)
            return -1;
        t->v = g;
        t->cap = cap;
    }
    t->v[t->n++] = id;
    return 0;
}

static int push_text(pn_model *model, ids_t *t, const char *s)
{
    int n = 0, rc = 0;
    int *ids = pn_bpe_encode(model->tokenizer, s, &n);
    for (int i = 0; ids && i < n && rc == 0; i++)
        rc = push_id(t, ids[i]);
    free(ids);
    return ids || n == 0 ? rc : -1;
}

/* ---- text rows: text_projection(text_embedding(id)) ----------------------------------------- */

static int text_rows(const pn_q3tts_model *m, const int *ids, int n, float *out)
{
    const pn_voc_ops *ops = m->ops;
    const size_t nd = (size_t)n * m->d;
    pn_vbuf x = { 0 }, h = { 0 };
    float *host = malloc(sizeof(float) * nd);
    int rc = -1;
    if (!host || ops->alloc(&x, nd) || ops->alloc(&h, nd))
        goto out;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= m->text_vocab)
            goto out;
        pn_q3tts_bf16_row(m->text_emb + (size_t)ids[i] * m->d, m->d, host + (size_t)i * m->d);
    }
    ops->upload(&x, host, nd);
    ops->linear(n, m->d, m->d, &x, &m->fc1_w, &m->fc1_b, &h);
    ops->act(PN_VOC_ACT_SILU, 0.0f, nd, &h, &h);
    ops->linear(n, m->d, m->d, &h, &m->fc2_w, &m->fc2_b, &x);
    rc = ops->download(out, &x, nd);
out:
    free(host);
    if (x.ptr)
        ops->release(&x);
    if (h.ptr)
        ops->release(&h);
    return rc;
}

static void codec_row(const pn_q3tts_model *m, int id, float *out)
{
    pn_q3tts_bf16_row(m->codec_emb + (size_t)id * m->d, m->d, out);
}

static void add_row(float *y, const float *x, int d)
{
    for (int i = 0; i < d; i++)
        y[i] += x[i];
}

/* ---- the code predictor --------------------------------------------------------------------- */

typedef struct {
    const pn_q3tts_model *m;
    pn_vbuf k[Q3T_MAX_CP_LAYERS], v[Q3T_MAX_CP_LAYERS];   /* [CP_POS][kv heads * head_dim] */
    pn_vbuf h, xn, q, kk, vv, kx, vx, a, f1, f2, mask, in, proj, logits;
    int pos;
} cp_run;

static void cp_free(cp_run *r)
{
    const pn_voc_ops *ops = r->m->ops;
    pn_vbuf *all[] = { &r->h, &r->xn, &r->q, &r->kk, &r->vv, &r->kx, &r->vx, &r->a, &r->f1, &r->f2, &r->mask,
                       &r->in, &r->proj, &r->logits };
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        if (all[i]->ptr)
            ops->release(all[i]);
    for (int l = 0; l < Q3T_MAX_CP_LAYERS; l++) {
        if (r->k[l].ptr)
            ops->release(&r->k[l]);
        if (r->v[l].ptr)
            ops->release(&r->v[l]);
    }
}

static int cp_init(cp_run *r, const pn_q3tts_model *m)
{
    const q3t_code_predictor *c = &m->cp;
    const pn_voc_ops *ops = m->ops;
    const size_t qd = (size_t)c->heads * c->head_dim, kd = (size_t)c->kv_heads * c->head_dim, P = CP_POS;
    memset(r, 0, sizeof(*r));
    r->m = m;
    int bad = ops->alloc(&r->h, P * c->d) || ops->alloc(&r->xn, P * c->d) || ops->alloc(&r->q, P * qd) ||
              ops->alloc(&r->kk, P * kd) || ops->alloc(&r->vv, P * kd) || ops->alloc(&r->kx, P * qd) ||
              ops->alloc(&r->vx, P * qd) || ops->alloc(&r->a, P * qd) || ops->alloc(&r->f1, P * c->ffn) ||
              ops->alloc(&r->f2, P * c->ffn) || ops->alloc(&r->mask, (size_t)c->heads * P * P) ||
              ops->alloc(&r->in, 2 * (size_t)m->d) || ops->alloc(&r->proj, 2 * (size_t)c->d) ||
              ops->alloc(&r->logits, (size_t)c->vocab);
    for (int l = 0; !bad && l < c->layers; l++)
        bad = ops->alloc(&r->k[l], P * kd) || ops->alloc(&r->v[l], P * kd);
    if (bad)
        cp_free(r);
    return bad ? -1 : 0;
}

static pn_vbuf view(const pn_vbuf *b, size_t off, size_t n)
{
    return (pn_vbuf){ b->ptr + off, n };
}

/* Append n rows (r->proj, already projected) at r->pos; the last row's final-normed hidden into r->xn row 0. */
static void cp_forward(cp_run *r, int n)
{
    const pn_q3tts_model *m = r->m;
    const q3t_code_predictor *c = &m->cp;
    const pn_voc_ops *ops = m->ops;
    const int H = c->heads, KV = c->kv_heads, hd = c->head_dim, D = c->d, rep = H / KV;
    const size_t qd = (size_t)H * hd, kd = (size_t)KV * hd, tk = (size_t)r->pos + n;
    float mh[16 * CP_POS * CP_POS];

    ops->axpbz((size_t)n * D, 1.0f, &r->proj, 0.0f, NULL, &r->h);
    for (int h = 0; h < H; h++)
        for (int i = 0; i < n; i++)
            for (size_t j = 0; j < tk; j++)
                mh[((size_t)h * n + i) * tk + j] = (int)j <= r->pos + i ? 0.0f : -1e30f;
    ops->upload(&r->mask, mh, (size_t)H * n * tk);
    pn_voc_attn ap = { .heads = H, .t_q = n, .t_k = (int)tk, .dim = hd, .scale = 1.0f / sqrtf((float)hd) };
    for (int l = 0; l < c->layers; l++) {
        const q3t_cp_layer *L = &c->layer[l];
        ops->rms_norm(n, D, c->eps, &r->h, &L->in_norm, &r->xn);
        ops->linear(n, D, (int)qd, &r->xn, &L->q, NULL, &r->q);
        ops->linear(n, D, (int)kd, &r->xn, &L->k, NULL, &r->kk);
        ops->linear(n, D, (int)kd, &r->xn, &L->v, NULL, &r->vv);
        ops->rms_norm(n * H, hd, c->eps, &r->q, &L->q_norm, &r->q);
        ops->rms_norm(n * KV, hd, c->eps, &r->kk, &L->k_norm, &r->kk);
        ops->rope_neox(n, H, hd, r->pos, c->theta, &r->q);
        ops->rope_neox(n, KV, hd, r->pos, c->theta, &r->kk);
        pn_vbuf kc = view(&r->k[l], (size_t)r->pos * kd, (size_t)n * kd);
        pn_vbuf vc = view(&r->v[l], (size_t)r->pos * kd, (size_t)n * kd);
        ops->axpbz((size_t)n * kd, 1.0f, &r->kk, 0.0f, NULL, &kc);
        ops->axpbz((size_t)n * kd, 1.0f, &r->vv, 0.0f, NULL, &vc);
        for (size_t t = 0; t < tk; t++)   /* GQA: query head h reads kv head h / rep */
            for (int h = 0; h < H; h++) {
                pn_vbuf ks = view(&r->k[l], t * kd + (size_t)(h / rep) * hd, (size_t)hd);
                pn_vbuf vs = view(&r->v[l], t * kd + (size_t)(h / rep) * hd, (size_t)hd);
                pn_vbuf kdst = view(&r->kx, t * qd + (size_t)h * hd, (size_t)hd);
                pn_vbuf vdst = view(&r->vx, t * qd + (size_t)h * hd, (size_t)hd);
                ops->axpbz((size_t)hd, 1.0f, &ks, 0.0f, NULL, &kdst);
                ops->axpbz((size_t)hd, 1.0f, &vs, 0.0f, NULL, &vdst);
            }
        ops->attn(&ap, &r->q, &r->kx, &r->vx, &r->mask, &r->a);
        ops->linear(n, (int)qd, D, &r->a, &L->o, NULL, &r->xn);
        ops->axpbz((size_t)n * D, 1.0f, &r->h, 1.0f, &r->xn, &r->h);
        ops->rms_norm(n, D, c->eps, &r->h, &L->post_norm, &r->xn);
        ops->linear(n, D, c->ffn, &r->xn, &L->gate, NULL, &r->f1);
        ops->linear(n, D, c->ffn, &r->xn, &L->up, NULL, &r->f2);
        ops->act(PN_VOC_ACT_SILU, 0.0f, (size_t)n * c->ffn, &r->f1, &r->f1);
        ops->mul((size_t)n * c->ffn, &r->f1, &r->f2, &r->f1);
        ops->linear(n, c->ffn, D, &r->f1, &L->down, NULL, &r->xn);
        ops->axpbz((size_t)n * D, 1.0f, &r->h, 1.0f, &r->xn, &r->h);
    }
    pn_vbuf last = view(&r->h, (size_t)(n - 1) * D, (size_t)D);
    ops->rms_norm(1, D, c->eps, &last, &c->norm, &r->xn);
    r->pos += n;
}

/* Codebooks 1-15 of one frame from the talker's hidden state and codebook 0 (into codes[1..15]); each step is fed
 * the previous pick, or forced[] when given; each step reported to o->on_step. */
static int cp_frame(cp_run *r, const float *hidden, int c0, const pn_q3t_sampling *s, uint64_t *rng, int *codes,
                    const int *forced, const pn_q3tts_gen_opts *o, int frame)
{
    const pn_q3tts_model *m = r->m;
    const q3t_code_predictor *c = &m->cp;
    const pn_voc_ops *ops = m->ops;
    float rows[2 * 2048], logits[4096];
    if (m->d > 2048 || c->vocab > 4096)
        return -1;
    r->pos = 0;
    memcpy(rows, hidden, sizeof(float) * (size_t)m->d);
    codec_row(m, c0, rows + m->d);
    for (int k = 0; k < Q3T_CODEBOOKS - 1; k++) {
        int n = k == 0 ? 2 : 1;
        if (k > 0)
            pn_q3tts_bf16_row(c->emb[k - 1] + (size_t)(forced ? forced[k] : codes[k]) * m->d, m->d, rows);
        if (m->cp_dev) {   /* the code predictor on a device (qwen3tts_cp_dev.h) */
            if (m->cp_dev->step(m->cp_dev->ctx, k, rows, n, logits) != 0)
                return -1;
        } else {
            ops->upload(&r->in, rows, (size_t)n * m->d);
            ops->linear(n, m->d, c->d, &r->in, &c->proj_w, &c->proj_b, &r->proj);
            cp_forward(r, n);
            ops->linear(1, c->d, c->vocab, &r->xn, &c->head[k], NULL, &r->logits);
            ops->download(logits, &r->logits, (size_t)c->vocab);
        }
        if ((codes[k + 1] = pn_q3t_sample(logits, c->vocab, s, NULL, 0, rng)) < 0)
            return -1;
        if (o->on_step)
            o->on_step(o->step_user, frame, k + 1, logits, c->vocab, codes[k + 1]);
    }
    return 0;
}

/* ---- the prompt --------------------------------------------------------------------------------- */

typedef struct {
    float *rows;    /* prompt rows [n][d] */
    int n;
    float *trail;   /* trailing text rows [n_trail][d] */
    int n_trail;
} prompt_t;

static int build_prompt(pn_model *model, const pn_q3tts_model *m, const pn_q3tts_gen_opts *o, prompt_t *p)
{
    const int d = m->d, lang = pn_q3tts_lang(m, o->lang);
    ids_t role = { 0 }, text = { 0 };
    int codec[8], nc = 0, rc = -1;
    float *specials = malloc(sizeof(float) * 3 * (size_t)d);   /* tts_bos, tts_eos, tts_pad */
    int sp_ids[3] = { m->tts_bos, m->tts_eos, m->tts_pad };

    if (!specials || push_id(&role, m->im_start) || push_text(model, &role, "assistant\n") ||
        push_text(model, &text, o->text) || text.n < 1 || text_rows(m, sp_ids, 3, specials) != 0)
        goto out;
    const float *tts_bos = specials, *tts_eos = specials + d, *tts_pad = specials + 2 * d;
    if (lang < 0) {
        codec[nc++] = m->nothink;
        codec[nc++] = m->think_bos;
        codec[nc++] = m->think_eos;
    } else {
        codec[nc++] = m->think;
        codec[nc++] = m->think_bos;
        codec[nc++] = lang;
        codec[nc++] = m->think_eos;
    }
    const int n_codec = nc + (o->xvec ? 1 : 0) + 2;   /* prefix, speaker, pad, bos */
    /* streaming: the first text token + codec bos closes the prompt, the rest of the text trails one row per
     * frame; non-streaming: every text row + codec pad, tts_eos + codec pad, tts_pad + codec bos, frames add
     * tts_pad. One extra row past the prompt stashes tts_pad for the frames. */
    const int tail = o->non_streaming ? text.n + 2 : 1;
    p->n = role.n + (n_codec - 1) + tail;
    p->n_trail = o->non_streaming ? 0 : text.n;        /* text[1:] + tts_eos */
    p->rows = malloc(sizeof(float) * (size_t)(p->n + 1) * d);
    p->trail = malloc(sizeof(float) * (size_t)(p->n_trail ? p->n_trail : 1) * d);
    if (!p->rows || !p->trail || text_rows(m, role.v, role.n, p->rows) != 0)
        goto out;
    float *r = p->rows + (size_t)role.n * d, row[4096];
    for (int i = 0; i < n_codec - 1; i++, r += d) {   /* tts_pad x (n_codec - 2), tts_bos, + codec rows */
        memcpy(r, i < n_codec - 2 ? tts_pad : tts_bos, sizeof(float) * (size_t)d);
        if (i < nc)
            codec_row(m, codec[i], row);
        else if (o->xvec && i == nc)
            memcpy(row, o->xvec, sizeof(float) * (size_t)d);
        else
            codec_row(m, m->codec_pad, row);
        add_row(r, row, d);
    }
    if (o->non_streaming) {
        if (text_rows(m, text.v, text.n, r) != 0)
            goto out;
        codec_row(m, m->codec_pad, row);
        for (int i = 0; i < text.n; i++, r += d)
            add_row(r, row, d);
        memcpy(r, tts_eos, sizeof(float) * (size_t)d);
        add_row(r, row, d);
        r += d;
        memcpy(r, tts_pad, sizeof(float) * (size_t)d);
    } else {
        if (text_rows(m, text.v, 1, r) != 0)   /* the first text token + codec bos */
            goto out;
        if (text.n > 1 && text_rows(m, text.v + 1, text.n - 1, p->trail) != 0)
            goto out;
        memcpy(p->trail + (size_t)(text.n - 1) * d, tts_eos, sizeof(float) * (size_t)d);
    }
    codec_row(m, m->codec_bos, row);
    add_row(r, row, d);
    memcpy(p->rows + (size_t)p->n * d, tts_pad, sizeof(float) * (size_t)d);   /* stashed past the prompt */
    rc = 0;
out:
    free(specials);
    free(role.v);
    free(text.v);
    return rc;
}

/* ---- generate ------------------------------------------------------------------------------------- */

int pn_q3tts_generate(pn_model *model, const pn_q3tts_gen_opts *o, int **codes_out, int *frames_out, char *err,
                      size_t err_cap)
{
    pn_q3tts_model *m = model ? model->tts : NULL;
    pn_state *st = NULL;
    pn_asr_decoder dec = { 0 };
    prompt_t p = { 0 };
    cp_run cp;
    ids_t hist = { 0 }, all = { 0 };
    int rc = -1, have_cp = 0, have_dec = 0;
    float *logits = NULL, *raw = NULL, *hidden = NULL, *row = NULL;
    uint32_t *zero = NULL;
    unsigned char *use = NULL;

    *codes_out = NULL;
    *frames_out = 0;
    if (!m || !o || !o->text || m->d > 4096) {
        snprintf(err, err_cap, "not a Qwen3-TTS model");
        return -1;
    }
    pn_q3t_sampling ts = m->talker_sampling, cs = m->cp_sampling;
    if (o->greedy)
        ts.temperature = cs.temperature = 0.0f;
    if (o->repetition_penalty > 0.0f)
        ts.repetition_penalty = o->repetition_penalty;
    uint64_t rng = o->seed ? o->seed : 0x9e3779b97f4a7c15ull;
    const int max_frames = o->max_frames > 0 ? o->max_frames : m->max_frames, d = m->d;
    if (build_prompt(model, m, o, &p) != 0) {
        snprintf(err, err_cap, "the text did not tokenize");
        goto out;
    }
    for (int i = 0; o->force_codes && i < o->n_force_frames * Q3T_CODEBOOKS; i++)
        if (o->force_codes[i] < 0 || o->force_codes[i] >= m->cp.vocab) {
            snprintf(err, err_cap, "forced code %d (frame %d) is not a codebook entry", o->force_codes[i],
                     i / Q3T_CODEBOOKS);
            goto out;
        }
    const int ring = model->config.ctx_cap;
    if (ring > 0 && p.n + max_frames > ring) {
        snprintf(err, err_cap, "prompt (%d rows) + %d frames exceed the KV ring (%d positions)", p.n, max_frames, ring);
        goto out;
    }
    logits = malloc(sizeof(float) * (size_t)m->codec_vocab);
    raw = malloc(sizeof(float) * (size_t)m->codec_vocab);   /* on_step sees the logits before the sampler masks them */
    hidden = malloc(sizeof(float) * (size_t)d);
    row = malloc(sizeof(float) * (size_t)d);
    zero = calloc((size_t)p.n, sizeof(uint32_t));
    use = malloc((size_t)p.n);
    if (!logits || !raw || !hidden || !row || !zero || !use || !(st = pn_state_new(model)) || cp_init(&cp, m) != 0) {
        snprintf(err, err_cap, "out of memory");
        goto out;
    }
    have_cp = 1;
    if (pn_asr_decoder_cpu(&dec, model, st) != 0) {
        snprintf(err, err_cap, "the talker decoder did not start");
        goto out;
    }
    have_dec = 1;
    memset(use, 1, (size_t)p.n);
    if (dec.reset(dec.ctx) != 0 || dec.prefill(dec.ctx, zero, p.rows, use, p.n, logits, hidden) != 0) {
        snprintf(err, err_cap, "the talker prefill failed");
        goto out;
    }
    const float *tts_pad = p.rows + (size_t)p.n * d;
    const int n_steps = o->force_codes ? (o->n_force_frames < max_frames ? o->n_force_frames : max_frames) : max_frames;
    for (int f = 0; f <= n_steps; f++) {
        int codes[Q3T_CODEBOOKS];
        const int *forced = o->force_codes && f < n_steps ? o->force_codes + (size_t)f * Q3T_CODEBOOKS : NULL;
        if (f == n_steps) {   /* past the last frame: the forced run's closing step (its eos logit) */
            if (o->force_codes && o->on_step)
                o->on_step(o->step_user, f, 0, logits, m->codec_vocab, -1);
            break;
        }
        memcpy(raw, logits, sizeof(float) * (size_t)m->codec_vocab);
        if ((codes[0] = pn_q3t_sample(logits, m->codec_vocab, &ts, hist.v, hist.n, &rng)) < 0) {
            snprintf(err, err_cap, "every codec id was masked");
            goto out;
        }
        if (o->on_step)
            o->on_step(o->step_user, f, 0, raw, m->codec_vocab, codes[0]);
        if (codes[0] == m->codec_eos && !forced)
            break;
        const int c0 = forced ? forced[0] : codes[0];
        if (cp_frame(&cp, hidden, c0, &cs, &rng, codes, forced, o, f) != 0 || push_id(&hist, c0)) {
            snprintf(err, err_cap, "the code predictor failed");
            goto out;
        }
        for (int k = 0; k < Q3T_CODEBOOKS; k++)
            if (push_id(&all, codes[k])) {
                snprintf(err, err_cap, "out of memory");
                goto out;
            }
        const int *in = forced ? forced : codes;
        codec_row(m, in[0], row);   /* next input: the frame's 16 codebook embeddings + its text row */
        for (int k = 1; k < Q3T_CODEBOOKS; k++) {
            float e[4096];
            pn_q3tts_bf16_row(m->cp.emb[k - 1] + (size_t)in[k] * d, d, e);
            add_row(row, e, d);
        }
        add_row(row, f < p.n_trail ? p.trail + (size_t)f * d : tts_pad, d);
        if (dec.prefill(dec.ctx, zero, row, use, 1, logits, hidden) != 0) {
            snprintf(err, err_cap, "the talker step failed");
            goto out;
        }
    }
    *codes_out = all.v;
    *frames_out = all.n / Q3T_CODEBOOKS;
    all.v = NULL;
    rc = 0;
out:
    if (have_dec)
        pn_asr_decoder_close(&dec);
    if (have_cp)
        cp_free(&cp);
    if (st)
        pn_state_free(st);
    free(p.rows);
    free(p.trail);
    free(logits);
    free(raw);
    free(hidden);
    free(row);
    free(zero);
    free(use);
    free(hist.v);
    free(all.v);
    return rc;
}
