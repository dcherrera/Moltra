/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_forward.c
 * @brief  Inkling 2 Mini CPU reference: state, attention with relative bias and sink, routed
 *         experts, loop controllers, one layer visit and the 48-visit (tiny: 10) token step.
 * Follows llama.cpp's graph (src/models/inkling2.cpp, inkling2-loop.cpp at 74e7f446) op for op;
 * fp32 everywhere, weights through pn_qmv.
 * @status New 2026-12-15.
 * @issues None
 * @todo   None
 */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../formats/gguf_dequant.h"
#include "inkling2.h"
#include "inkling2_sumorder.h"
#include "inkling2_attnprobe.h"
#include "inkling2_ctlform.h"
#include "inkling2_ctlattn.h"
#include "../core/pn_fbits.h"
#include "tt/tests/ft_tt_ikres_model.h"
#include "../oracle/inkling2_mix_model.h"

#define MAX_BLOCKS 16

static pn_ik_trace_fn g_trace;
static void *g_trace_user;

void pn_ik_trace_emit(const char *name, int slot, const float *v, int n) {
    if (g_trace)
        g_trace(name, slot, v, n, g_trace_user);
}

void pn_ik_set_trace(pn_ik_trace_fn fn, void *user) {
    g_trace = fn;
    g_trace_user = user;
}

#define TRACE(name, slot, v, n) \
    do { \
        if (g_trace) \
            g_trace(name, slot, v, n, g_trace_user); \
    } while (0)

/* The profile (pn_ik_set_profile): host wall per op family, exclusive (a nested family's time is its own), and
 * the share of it spent in the dense matmuls (mv). */
enum { P_OTHER, P_EMBED, P_ATTN_IN, P_CTRL, P_QKV, P_KV_OPS, P_ATTEND, P_GATE_O, P_FFN_IN, P_MOE, P_FFN_OUT, P_HEAD, P_N };
static const char *const g_prof_name[P_N] = {"other",  "embed",   "attn_in", "ctrl", "qkv",     "kv_ops",
                                             "attend", "gate_o", "ffn_in",  "moe",  "ffn_out", "head"};
static int g_prof_on, g_prof_cur, g_prof_stack[8], g_prof_depth;
static double g_prof_s[P_N], g_prof_mv_s[P_N], g_prof_mv_host_s[P_N], g_prof_mark;
static long g_prof_mv_n[P_N], g_prof_mv_host_n[P_N];

static double prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void prof_charge(void) {
    const double now = prof_now();
    g_prof_s[g_prof_cur] += now - g_prof_mark;
    g_prof_mark = now;
}

/* Enter family b (until prof_leave). */
static void prof_enter(int b) {
    if (!g_prof_on)
        return;
    prof_charge();
    if (g_prof_depth == (int)(sizeof(g_prof_stack) / sizeof(g_prof_stack[0])))
        abort();
    g_prof_stack[g_prof_depth++] = g_prof_cur;
    g_prof_cur = b;
}

static void prof_leave(void) {
    if (!g_prof_on)
        return;
    prof_charge();
    g_prof_cur = g_prof_stack[--g_prof_depth];
}

void pn_ik_set_profile(int on) {
    memset(g_prof_s, 0, sizeof(g_prof_s));
    memset(g_prof_mv_s, 0, sizeof(g_prof_mv_s));
    memset(g_prof_mv_n, 0, sizeof(g_prof_mv_n));
    memset(g_prof_mv_host_s, 0, sizeof(g_prof_mv_host_s));
    memset(g_prof_mv_host_n, 0, sizeof(g_prof_mv_host_n));
    g_prof_on = on, g_prof_cur = P_OTHER, g_prof_depth = 0;
    g_prof_mark = prof_now();
}

void pn_ik_profile_report(FILE *f, double tokens) {
    double total = 0.0;

    if (!g_prof_on || tokens <= 0.0)
        return;
    prof_charge();
    for (int b = 0; b < P_N; b++)
        total += g_prof_s[b];
    fprintf(f, "inkling2 profile: %.1f ms/token host wall over %.0f tokens; family ms/token (of it in dense mv, "
               "mv calls/token; of those on the CPU):\n", 1e3 * total / tokens, tokens);
    for (int b = 0; b < P_N; b++)
        if (g_prof_s[b] > 0.0)
            fprintf(f, "inkling2 profile:   %-8s %8.2f ms  (mv %8.2f ms, %6.1f calls; cpu %8.2f ms, %6.1f calls)  "
                       "%5.1f %%\n", g_prof_name[b], 1e3 * g_prof_s[b] / tokens, 1e3 * g_prof_mv_s[b] / tokens,
                    (double)g_prof_mv_n[b] / tokens, 1e3 * g_prof_mv_host_s[b] / tokens,
                    (double)g_prof_mv_host_n[b] / tokens, 100.0 * g_prof_s[b] / total);
}

static float *zalloc(size_t n) {
    float *p = calloc(n ? n : 1, sizeof(float));
    if (!p)
        abort();
    return p;
}

pn_ik_state *pn_ik_state_new(const pn_ik_model *m, int ctx) {
    const pn_ik_hparams *hp = &m->hp;
    const size_t KD = (size_t)(hp->head_dim * hp->n_head_kv), E = (size_t)hp->n_embd, past = (size_t)(hp->conv - 1);
    pn_ik_state *s = calloc(1, sizeof(*s));
    if (!s)
        return NULL;
    s->ctx = ctx;
    for (int i = 0; i < hp->n_slot; i++) {
        s->slots[i].k = zalloc((size_t)ctx * KD);
        s->slots[i].v = zalloc((size_t)ctx * KD);
        s->slots[i].hk = zalloc(past * KD);
        s->slots[i].hv = zalloc(past * KD);
        s->slots[i].ha = zalloc(past * E);
        s->slots[i].hf = zalloc(past * E);
    }
    return s;
}

void pn_ik_state_free(pn_ik_state *s) {
    if (!s)
        return;
    for (int i = 0; i < PN_IK_MAX_SLOTS; i++) {
        free(s->slots[i].k);
        free(s->slots[i].v);
        free(s->slots[i].hk);
        free(s->slots[i].hv);
        free(s->slots[i].ha);
        free(s->slots[i].hf);
    }
    free(s);
}

static float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* bf16 of v, round to nearest even (the floor model's operand rounding; values here are finite). */
static float bf16f(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static void bf16_all(float *v, int n) {
    for (int i = 0; i < n; i++)
        v[i] = bf16f(v[i]);
}

/* A dense matmul y = W x: on the backend when the model has one (the card, inkling2_tt.c; a failure
 * fails the token), else the CPU, with bf16 operands and output under the floor model. */
static int g_mv_failed;

/* 1 when the CPU ran it. */
static int mv_run(const pn_ik_model *m, const pn_qweight *w, const float *x, float *y) {
    const int rc = m->mv_fn ? m->mv_fn(m->mv_user, w, x, y) : 1;

    if (rc < 0)
        g_mv_failed = 1;
    if (rc != 1)
        return 0;
    if (m->dense_bf16) {
        float *xb = zalloc((size_t)w->cols);
        for (int i = 0; i < w->cols; i++)
            xb[i] = bf16f(x[i]);
        pn_qmv(w, xb, y);
        bf16_all(y, w->rows);
        free(xb);
        return 1;
    }
    pn_qmv(w, x, y);
    return 1;
}

static void mv(const pn_ik_model *m, const pn_qweight *w, const float *x, float *y) {
    double t0, dt;
    int cpu;

    if (!g_prof_on) {
        (void)mv_run(m, w, x, y);
        return;
    }
    t0 = prof_now();
    cpu = mv_run(m, w, x, y);
    dt = prof_now() - t0;
    g_prof_mv_s[g_prof_cur] += dt;
    g_prof_mv_n[g_prof_cur]++;
    if (cpu) {
        g_prof_mv_host_s[g_prof_cur] += dt;
        g_prof_mv_host_n[g_prof_cur]++;
    }
}

/* (1 - tanh(F d)) * cur + tanh(G d) * msg, d = Down [rms(cur); rms(msg)] */
static void control(const pn_ik_model *m, const pn_ik_layer *L, int c, const float *cur, const float *msg,
                    float *out) {
    const int E = m->hp.n_embd, R = m->hp.gate_rank;
    float *g = zalloc((size_t)(2 * E)), *d = zalloc((size_t)R), *gain = zalloc((size_t)E), *forget = zalloc((size_t)E);
    prof_enter(P_CTRL);
    pn_ik_rmsnorm(cur, NULL, E, 1e-6f, g);
    pn_ik_rmsnorm(msg, NULL, E, 1e-6f, g + E);
    mv(m, &L->ctrl_down[c], g, d);
    mv(m, &L->ctrl_gain[c], d, gain);
    mv(m, &L->ctrl_forget[c], d, forget);
    for (int i = 0; i < E; i++)
        out[i] = (cur[i] - tanhf(forget[i]) * cur[i]) + tanhf(gain[i]) * msg[i];
    prof_leave();
    free(g);
    free(d);
    free(gain);
    free(forget);
}

/* One query against slot `sl` positions [0, pos]: out [n_head * head_dim]. */
static void attend(const pn_ik_model *m, const pn_ik_layer *L, int il, const pn_ik_slot *sl, int pos, const float *q,
                   const float *r, const float *sink, float *out) {
    const pn_ik_hparams *hp = &m->hp;
    const int hd = hp->head_dim, KD = hd * hp->n_head_kv, group = hp->n_head / hp->n_head_kv;
    const float scale = 1.0f / sqrtf((float)hd);
    float *p = zalloc((size_t)pos + 1);
    unsigned char *keep = calloc((size_t)pos + 1, 1);
    if (!keep)
        abort();
    for (int h = 0; h < hp->n_head; h++) {
        const int g = h / group;
        float mx = 0.0f; /* the zero sink logit takes part in the max */
        double sum = 0.0;
        for (int j = 0; j <= pos; j++) {
            const int dist = pos - j;
            float bias = 0.0f, dot = 0.0f;
            keep[j] = !(hp->is_swa[il] && dist >= hp->swa);
            if (!keep[j])
                continue;
            if (dist < L->rel_rows)
                for (int k = 0; k < hp->n_rel; k++)
                    bias += r[h * hp->n_rel + k] * L->rel_bias[dist * hp->n_rel + k];
            for (int i = 0; i < hd; i++)
                dot += sl->k[(size_t)j * (size_t)KD + (size_t)(g * hd + i)] * q[h * hd + i];
            p[j] = dot * scale + (bias - sink[h]);
            mx = fmaxf(mx, p[j]);
        }
        for (int j = 0; j <= pos; j++) {
            p[j] = keep[j] ? expf(p[j] - mx) : 0.0f;
            sum += p[j];
        }
        sum += expf(0.0f - mx);
        for (int i = 0; i < hd; i++) {
            float acc = 0.0f;
            for (int j = 0; j <= pos; j++)
                acc += p[j] * sl->v[(size_t)j * (size_t)KD + (size_t)(g * hd + i)];
            out[h * hd + i] = (float)(acc / sum);
        }
    }
    free(p);
    free(keep);
}

/* v rounded to bf16 when `bit` is in the attention floor's mask. */
static float attn_round(unsigned mask, unsigned bit, float v) {
    return (mask & bit) ? bf16f(v) : v;
}

/* attend() as the card's ikattn computes it, for the attention floor (m->attn_bf16 != 0): a flash decode over
 * 256-position blocks from position 0, the running (max, sum, output) seeded (sink, 1, 0), every intermediate in
 * fp32 and rounded to bf16 where the mask names a point the card packs. The sink logit is the seed max, as there;
 * the same softmax as attend(), in another order. */
static void attend_floor(const pn_ik_model *m, const pn_ik_layer *L, int il, const pn_ik_slot *sl, int pos,
                         const float *q, const float *r, const float *sink, float *out) {
    const pn_ik_hparams *hp = &m->hp;
    const unsigned f = m->attn_bf16;
    const int hd = hp->head_dim, KD = hd * hp->n_head_kv, group = hp->n_head / hp->n_head_kv, B = 256;
    const float scale = attn_round(f, PN_IK_ATTN_BF16_IN, 1.0f / sqrtf((float)hd));
    float *s = zalloc((size_t)B), *qs = zalloc((size_t)hd), *o = zalloc((size_t)hd), *rr = zalloc((size_t)hp->n_rel);
    unsigned char *keep = calloc((size_t)B, 1);
    if (!keep)
        abort();
    /* No rounding bits: the flash form in fp32 under m->attn_order (0 is this 256-block sequential form). */
    if ((f & PN_IK_ATTN_BF16_ALL) == 0) {
        for (int h = 0; h < hp->n_head; h++) {
            const int g = h / group;

            for (int i = 0; i < hd; i++)
                qs[i] = q[h * hd + i] * scale;
            for (int k = 0; k < hp->n_rel; k++)
                rr[k] = r[h * hp->n_rel + k];
            pn_ik_flash_order(qs, rr, sl->k + (size_t)g * (size_t)hd, sl->v + (size_t)g * (size_t)hd, L->rel_bias,
                              pos + 1, hd, KD, hp->n_rel, L->rel_bias ? L->rel_rows : 0, hp->is_swa[il] ? hp->swa : 0,
                              sink[h], m->attn_order, out + (size_t)h * (size_t)hd);
        }
        free(s), free(qs), free(o), free(rr), free(keep);
        return;
    }
    for (int h = 0; h < hp->n_head; h++) {
        const int g = h / group;
        float mx = attn_round(f, PN_IK_ATTN_BF16_IN, sink[h]), l = 1.0f;
        for (int i = 0; i < hd; i++) {
            qs[i] = attn_round(f, PN_IK_ATTN_BF16_IN, attn_round(f, PN_IK_ATTN_BF16_IN, q[h * hd + i]) * scale);
            o[i] = 0.0f;
        }
        for (int k = 0; k < hp->n_rel; k++)
            rr[k] = attn_round(f, PN_IK_ATTN_BF16_IN, r[h * hp->n_rel + k]);
        for (int b0 = 0; b0 <= pos; b0 += B) {
            const int nb = pos - b0 + 1 < B ? pos - b0 + 1 : B;
            float mn = mx, lsum = 0.0f, c;
            for (int t = 0; t < nb; t++) {
                const int j = b0 + t, dist = pos - j;
                float acc = 0.0f;
                keep[t] = !(hp->is_swa[il] && dist >= hp->swa);
                if (!keep[t])
                    continue;
                for (int i = 0; i < hd; i++)
                    acc += qs[i] * attn_round(f, PN_IK_ATTN_BF16_KV, sl->k[(size_t)j * (size_t)KD + (size_t)(g * hd + i)]);
                if (dist < L->rel_rows)
                    for (int k = 0; k < hp->n_rel; k++)
                        acc += rr[k] * attn_round(f, PN_IK_ATTN_BF16_IN, L->rel_bias[dist * hp->n_rel + k]);
                s[t] = attn_round(f, PN_IK_ATTN_BF16_S, acc);
                mn = fmaxf(mn, s[t]);
            }
            mn = attn_round(f, PN_IK_ATTN_BF16_S, mn);
            for (int t = 0; t < nb; t++) {
                s[t] = keep[t] ? attn_round(f, PN_IK_ATTN_BF16_P, expf(s[t] - mn)) : 0.0f;
                lsum += s[t];
            }
            lsum = attn_round(f, PN_IK_ATTN_BF16_P, lsum);
            c = attn_round(f, PN_IK_ATTN_BF16_SUM, expf(mx - mn));
            l = attn_round(f, PN_IK_ATTN_BF16_SUM, attn_round(f, PN_IK_ATTN_BF16_SUM, l * c) + lsum);
            for (int i = 0; i < hd; i++) {
                float pv = 0.0f;
                for (int t = 0; t < nb; t++)
                    pv += s[t] * attn_round(f, PN_IK_ATTN_BF16_KV,
                                            sl->v[(size_t)(b0 + t) * (size_t)KD + (size_t)(g * hd + i)]);
                pv = attn_round(f, PN_IK_ATTN_BF16_O, pv);
                o[i] = attn_round(f, PN_IK_ATTN_BF16_O, attn_round(f, PN_IK_ATTN_BF16_O, o[i] * c) + pv);
            }
            mx = mn;
        }
        l = attn_round(f, PN_IK_ATTN_BF16_SUM, 1.0f / l);
        for (int i = 0; i < hd; i++)
            out[h * hd + i] = attn_round(f, PN_IK_ATTN_BF16_O, o[i] * l);
    }
    free(s), free(qs), free(o), free(rr), free(keep);
}

/* Every head under pn_ik_probe_attend(m->probe_attn): the card model with its points chosen. */
static void attend_probe(const pn_ik_model *m, const pn_ik_layer *L, int il, const pn_ik_slot *sl, int pos,
                         const float *q, const float *r, const float *sink, float *out) {
    const pn_ik_hparams *hp = &m->hp;
    const int hd = hp->head_dim, KD = hd * hp->n_head_kv, group = hp->n_head / hp->n_head_kv;

    for (int h = 0; h < hp->n_head; h++) {
        const int g = h / group;
        const pn_ik_probe pb = {q + h * hd, r + h * hp->n_rel, sl->k + (size_t)g * (size_t)hd,
                                sl->v + (size_t)g * (size_t)hd, L->rel_bias, pos + 1, hd, KD, hp->n_rel,
                                L->rel_bias ? L->rel_rows : 0, hp->is_swa[il] ? hp->swa : 0, sink[h],
                                1.0f / sqrtf((float)hd)};

        pn_ik_probe_attend(&pb, m->probe_attn, 256, out + (size_t)h * (size_t)hd, NULL, NULL);
    }
}

/* ===== The shadow probe (CPU only; inkling2_fwd_dump --shadow) =====
 * At every visit of the trajectory the forward runs, each pn_ik_probe_variants[] attention is computed from the
 * same q, r, sink and K / V cache, carried through the gate, W_o, the post conv (a copy of its history), the
 * residual / block mix, the loop controller and the FFN norm to the router, and its top-k set recorded. The
 * trajectory itself is untouched: one visit's perturbation each, no cascade. */
static FILE *g_shadow;
static float *g_sh_a;                    /* [NV][E] each variant's attention contribution */
static float g_sh_err[PN_IK_PROBE_NV][3]; /* score RMS, weight L1, output relative error vs variant 0 */
static int g_sh_pos = -1, g_sh_visit;
static int g_sh_fixcard = -1;            /* the card attention's variant (kind 5 mixes on it) */
static int g_sh_c3s = -1;                /* the three-piece card attention's (kind 6 mixes on it) */
static float *g_sh_x;                    /* [NV][E] each variant's router input */
static float *g_sh_m;                    /* [NV][E] a mix variant's mix output (+ norm), before a loop controller */
static int g_sh_mixonly;                 /* PN_IK_SHADOW_MIXONLY */
static float *g_sh_in;                   /* [3][E] the visit's attention-mix outputs before the controllers (kind 8) */
static float *g_sh_hkv;                  /* [2][conv - 1][KD] the k / v conv histories before the visit's conv */

void pn_ik_set_shadow(FILE *f) {
    const char *env = getenv("PN_IK_SHADOW_MIXONLY");

    g_shadow = f;
    g_sh_pos = -1;
    g_sh_visit = 0;
    g_sh_mixonly = env && strcmp(env, "0") != 0;
}

/* Mix-only: every attention variant but ref64 and base (and the kind-8 controller forms), and the card-attention mixes,
 * are not run (ids -1). */
static int shadow_skip(int vi) {
    const int kind = pn_ik_probe_variants[vi].kind;

    return g_sh_mixonly && vi > 0 && kind != 3 && kind != 4 && kind != 7 && kind != 8;
}

static void shadow_mv(void *user, const pn_qweight *w, const float *x, float *y);

static void shadow_attn(const pn_ik_model *m, const pn_ik_layer *L, int il, const pn_ik_slot *sl, int pos, float tau,
                        const float *msgs, const float *q, const float *r, const float *sink, const float *gate,
                        const float *base) {
    const pn_ik_hparams *hp = &m->hp;
    const int E = hp->n_embd, hd = hp->head_dim, KD = hd * hp->n_head_kv, group = hp->n_head / hp->n_head_kv;
    const int QD = hd * hp->n_head, n = pos + 1, H = hp->n_head, past = hp->conv - 1;
    const float scale = 1.0f / sqrtf((float)hd);
    pn_ik_model plain = *m;
    float *ov = zalloc((size_t)QD), *o0 = zalloc((size_t)QD), *qs = zalloc((size_t)hd), *wo = zalloc((size_t)E);
    float *hist = zalloc((size_t)(past > 0 ? past : 1) * (size_t)E);
    double *s0 = calloc((size_t)H * (size_t)n, sizeof(double)), *w0 = calloc((size_t)H * (size_t)(n + 1), sizeof(double));
    double *sv = calloc((size_t)n, sizeof(double)), *wv = calloc((size_t)n + 1, sizeof(double));

    if (!s0 || !w0 || !sv || !wv)
        abort();
    plain.moe_bf16 = 0, plain.dense_bf16 = 0, plain.attn_bf16 = 0;
    if (!g_sh_a)
        g_sh_a = zalloc((size_t)PN_IK_PROBE_NV * (size_t)E);
    for (int vi = 0; vi < PN_IK_PROBE_NV; vi++) {
        const pn_ik_probe_variant *V = &pn_ik_probe_variants[vi];
        double es = 0.0, ew = 0.0, eo = 0.0, no = 0.0;
        long ns = 0;

        if (V->kind == 8 && !shadow_skip(vi)) { /* the attention side recomputed under a controller form */
            const pn_ik_ca_visit vt = {{g_sh_in, g_sh_in + E, g_sh_in + 2 * E}, msgs, q, r, sink, gate, g_sh_hkv,
                                       g_sh_hkv + (size_t)(past > 0 ? past : 0) * (size_t)KD, sl->ha, sl->k, sl->v, il,
                                       pos, tau};
            int diff[3];

            pn_ik_ctl_attn(m, &vt, V->flags, shadow_mv, (void *)m, g_sh_a + (size_t)vi * (size_t)E, diff);
            for (int j = 0; j < 3; j++) /* counts: exact */
                g_sh_err[vi][j] = (float)diff[j];
            continue;
        }
        if (V->kind >= 4 || shadow_skip(vi)) { /* a mix variant: its attention is ref64's or fixcard's (shadow_route) */
            g_sh_err[vi][0] = g_sh_err[vi][1] = g_sh_err[vi][2] = pn_f32_nan();
            continue;
        }
        for (int h = 0; h < H && V->kind < 2; h++) {
            const int g = h / group;
            float *out = ov + (size_t)h * (size_t)hd;

            if (V->kind == 1) {
                for (int i = 0; i < hd; i++)
                    qs[i] = q[h * hd + i] * scale;
                pn_ik_flash_order(qs, r + h * hp->n_rel, sl->k + (size_t)g * (size_t)hd, sl->v + (size_t)g * (size_t)hd,
                                  L->rel_bias, n, hd, KD, hp->n_rel, L->rel_bias ? L->rel_rows : 0,
                                  hp->is_swa[il] ? hp->swa : 0, sink[h], V->flags, out);
                continue;
            }
            {
                const pn_ik_probe pb = {q + h * hd, r + h * hp->n_rel, sl->k + (size_t)g * (size_t)hd,
                                        sl->v + (size_t)g * (size_t)hd, L->rel_bias, n, hd, KD, hp->n_rel,
                                        L->rel_bias ? L->rel_rows : 0, hp->is_swa[il] ? hp->swa : 0, sink[h], scale};
                double *sd = vi == 0 ? s0 + (size_t)h * (size_t)n : sv, *wd = vi == 0 ? w0 + (size_t)h * (size_t)(n + 1) : wv;

                pn_ik_probe_attend(&pb, V->flags, V->block, out, sd, wd);
                if (vi == 0)
                    continue;
                for (int j = 0; j < n; j++) {
                    const double d = sv[j] - s0[(size_t)h * (size_t)n + (size_t)j];

                    if (pb.swa > 0 && (n - 1) - j >= pb.swa)
                        continue;
                    es += d * d, ns++;
                }
                for (int j = 0; j <= n; j++)
                    ew += fabs(wv[j] - w0[(size_t)h * (size_t)(n + 1) + (size_t)j]);
            }
        }
        if (V->kind == 2)
            memcpy(ov, o0, (size_t)QD * sizeof(float));
        if (V->kind == 3)
            memcpy(ov, base, (size_t)QD * sizeof(float));
        if (vi == 0)
            memcpy(o0, ov, (size_t)QD * sizeof(float));
        for (int i = 0; i < QD; i++)
            eo += (double)(ov[i] - o0[i]) * (double)(ov[i] - o0[i]), no += (double)o0[i] * (double)o0[i];
        g_sh_err[vi][0] = V->kind == 0 && ns ? (float)sqrt(es / (double)ns) : (V->kind == 0 ? 0.0f : pn_f32_nan());
        g_sh_err[vi][1] = V->kind == 0 ? (float)(ew / (double)H) : pn_f32_nan();
        g_sh_err[vi][2] = no > 0.0 ? (float)sqrt(eo / no) : 0.0f;
        for (int i = 0; i < QD; i++)
            ov[i] *= sigmoidf(gate[i]);
        mv(V->kind == 2 ? &plain : m, &L->wo, ov, wo);
        if (past > 0)
            memcpy(hist, sl->ha, (size_t)past * (size_t)E * sizeof(float));
        pn_ik_conv(wo, L->post_conv, hist, hp->conv, E, NULL, 0, g_sh_a + (size_t)vi * (size_t)E);
    }
    free(ov), free(o0), free(qs), free(wo), free(hist), free(s0), free(w0), free(sv), free(wv);
}

/* The visit's MoE on the backend (the card); the routing trace from its choice. */
static int moe_backend(const pn_ik_model *m, int il, int slot, const float *x, float *y) {
    const int k = m->hp.n_expert_used;
    int sel[64];
    float ids[64];

    if (m->moe_fn(m->moe_user, il, slot, x, y, sel) != 0)
        return -1;
    for (int t = 0; t < k; t++)
        ids[t] = (float)sel[t];
    TRACE("ffn_route", slot, ids, k);
    return 0;
}

/* Sigmoid router with a selection bias, top-k, renormalised x scale, softcapped SwiGLU experts. */
static int moe(const pn_ik_model *m, const pn_ik_layer *L, int il, int slot, const float *x_in, float *y) {
    const pn_ik_hparams *hp = &m->hp;
    const int E = hp->n_embd, F = hp->expert_ff, n = hp->n_expert, k = hp->n_expert_used;
    float *s, *sel_score, *gu, *act, *o, *x;
    int sel[64];
    float w[64], wsum = 0.0f;

    if (m->moe_fn)
        return moe_backend(m, il, slot, x_in, y);
    s = zalloc((size_t)n), sel_score = zalloc((size_t)n), gu = zalloc((size_t)(2 * F)), act = zalloc((size_t)F);
    o = zalloc((size_t)E), x = zalloc((size_t)E);
    memcpy(x, x_in, (size_t)E * sizeof(float));
    if (m->moe_bf16)
        bf16_all(x, E);
    pn_qmv(&L->router, x, s);
    for (int e = 0; e < n; e++) {
        s[e] = sigmoidf(s[e]);
        sel_score[e] = s[e] + (L->router_bias ? L->router_bias[e] : 0.0f);
    }
    for (int t = 0; t < k; t++) { /* descending, lowest index on a tie */
        int best = -1;
        for (int e = 0; e < n; e++) {
            int taken = 0;
            for (int u = 0; u < t; u++)
                taken |= sel[u] == e;
            if (!taken && (best < 0 || sel_score[e] > sel_score[best]))
                best = e;
        }
        sel[t] = best;
        w[t] = s[best];
        wsum += w[t];
    }
    if (g_trace) { /* the routing decision, rank order (expert ids as floats: exact), then the selection keys */
        float ids[64], keys[65], next = -FLT_MAX;
        for (int t = 0; t < k; t++) {
            ids[t] = (float)sel[t];
            keys[t] = sel_score[sel[t]];
        }
        for (int e = 0; e < n; e++) {
            int taken = 0;
            for (int u = 0; u < k; u++)
                taken |= sel[u] == e;
            if (!taken)
                next = fmaxf(next, sel_score[e]);
        }
        keys[k] = next;
        TRACE("ffn_route", slot, ids, k);
        TRACE("ffn_route_key", slot, keys, k + 1);
    }
    memset(y, 0, (size_t)E * sizeof(float));
    for (int t = 0; t < k; t++) {
        const float wt = w[t] / fmaxf(wsum, 1e-20f) * hp->route_scale;
        pn_qmv(&L->gate_up[sel[t]], x, gu);
        if (L->gate_up_t) /* NVFP4: the stack's second-level scale, on the matmul output */
            for (int i = 0; i < 2 * F; i++)
                gu[i] *= L->gate_up_t[sel[t]];
        for (int i = 0; i < F; i++) {
            const float g = gu[i], u = gu[F + i];
            act[i] = (hp->situ_beta * tanhf(g / hp->situ_beta)) * sigmoidf(g) * (hp->situ_linear * tanhf(u / hp->situ_linear));
        }
        if (m->moe_bf16) { /* the card's down: A = bf16(act x bf16(w T2)), the ranks summed, then rounded */
            const float ws = bf16f(wt * (L->down_t ? L->down_t[sel[t]] : 1.0f));
            for (int i = 0; i < F; i++)
                act[i] = bf16f(bf16f(act[i]) * ws);
            pn_qmv(&L->down[sel[t]], act, o);
            for (int i = 0; i < E; i++)
                y[i] += o[i];
            continue;
        }
        pn_qmv(&L->down[sel[t]], act, o);
        if (L->down_t)
            for (int i = 0; i < E; i++)
                o[i] *= L->down_t[sel[t]];
        for (int i = 0; i < E; i++)
            y[i] += o[i] * wt;
    }
    if (m->moe_bf16)
        bf16_all(y, E);
    free(s);
    free(sel_score);
    free(gu);
    free(act);
    free(o);
    free(x);
    return 0;
}

typedef struct {
    float *v[MAX_BLOCKS];
    int n;
} block_list;

static void blocks_push(block_list *b, const float *x, int n) {
    if (b->n == MAX_BLOCKS)
        abort();
    b->v[b->n] = zalloc((size_t)n);
    memcpy(b->v[b->n++], x, (size_t)n * sizeof(float));
}

static void blocks_free(block_list *b) {
    for (int i = 0; i < b->n; i++)
        free(b->v[i]);
    b->n = 0;
}

static void blocks_copy(block_list *dst, const block_list *src, int from, int n_embd) {
    blocks_free(dst);
    for (int i = from; i < src->n; i++)
        blocks_push(dst, src->v[i], n_embd);
}

/* The depth mix of the blocks and cur under nq queries into out [nq][E], each output then RMS-normed with gamma when
 * gamma != NULL. m->mix_card: the card's ikres arithmetic (ft_tt_ikres_model.h; the norm fused there). */
static void depth_mix(const pn_ik_model *m, const block_list *b, const float *cur, const float *queries, int nq,
                      const float *gamma, float *out) {
    const int E = m->hp.n_embd;

    if (m->mix_card) {
        const float *rows[MAX_BLOCKS + 1];

        for (int r = 0; r < b->n; r++)
            rows[r] = b->v[r];
        rows[b->n] = cur;
        ft_ikr_mix(rows, b->n + 1, queries, nq, E, gamma, m->hp.eps, out);
        return;
    }
    pn_ik_mix((const float *const *)b->v, b->n, cur, queries, nq, E, out);
    for (int j = 0; gamma && j < nq; j++)
        pn_ik_rmsnorm(out + (size_t)j * (size_t)E, gamma, E, m->hp.eps, out + (size_t)j * (size_t)E);
}

/* The attention input of each role (q, k, v) before the controllers: the depth mix. */
static void attn_mix(const pn_ik_model *m, const pn_ik_layer *L, int il, const float *cur, const block_list *blocks,
                     float *in[3]) {
    const int E = m->hp.n_embd, swa = m->hp.is_swa[il];
    float *mixed = zalloc((size_t)(3 * E));
    for (int j = 0; j < 3; j++)
        memcpy(in[j], cur, (size_t)E * sizeof(float));
    if (L->attn_query) {
        depth_mix(m, blocks, cur, L->attn_query, swa ? 1 : 3, NULL, mixed);
        for (int j = 0; j < 3; j++)
            memcpy(in[j], mixed + (swa ? 0 : j) * E, (size_t)E * sizeof(float));
    }
    free(mixed);
}

/* The attention input of each role (q, k, v), normed. */
static void attn_inputs(const pn_ik_model *m, const pn_ik_layer *L, int il, const float *cur, const block_list *blocks,
                        const float *msgs, float *in[3]) {
    const int E = m->hp.n_embd, swa = m->hp.is_swa[il];
    float *mixed = zalloc((size_t)(3 * E));
    attn_mix(m, L, il, cur, blocks, in);
    if (g_shadow) { /* the shadow's kind-8 forms start from the mix outputs */
        if (!g_sh_in)
            g_sh_in = zalloc((size_t)(3 * E));
        for (int j = 0; j < 3; j++)
            memcpy(g_sh_in + (size_t)j * (size_t)E, in[j], (size_t)E * sizeof(float));
    }
    if (msgs)
        for (int j = 0; j < 3; j++) {
            control(m, L, j, in[j], msgs + j * E, mixed);
            memcpy(in[j], mixed, (size_t)E * sizeof(float));
        }
    if (swa) {
        for (int j = 0; j < (msgs ? 3 : 1); j++)
            pn_ik_rmsnorm(in[j], L->attn_norm, E, m->hp.eps, in[j]);
        if (!msgs) {
            memcpy(in[1], in[0], (size_t)E * sizeof(float));
            memcpy(in[2], in[0], (size_t)E * sizeof(float));
        }
    } else {
        pn_ik_rmsnorm(in[0], L->q_norm, E, m->hp.eps, in[0]);
        pn_ik_rmsnorm(in[1], L->k_norm, E, m->hp.eps, in[1]);
        pn_ik_rmsnorm(in[2], L->v_norm, E, m->hp.eps, in[2]);
    }
    free(mixed);
}

/* The attention branch of one visit: returns the post-conv attention output in `a` [E]. */
static void attention(const pn_ik_model *m, const pn_ik_state *s, const pn_ik_layer *L, int il, int slot,
                      pn_ik_slot *sl, int pos, float tau, float *const in[3], const float *msgs, float *a) {
    const pn_ik_hparams *hp = &m->hp;
    const int E = hp->n_embd, hd = hp->head_dim, QD = hd * hp->n_head, KD = hd * hp->n_head_kv;
    const int global = !hp->is_swa[il], NR = hp->n_rel * hp->n_head;
    float *q = zalloc((size_t)QD), *kp = zalloc((size_t)KD), *vp = zalloc((size_t)KD), *r = zalloc((size_t)NR);
    float *sink = zalloc((size_t)hp->n_head), *o = zalloc((size_t)QD), *gate = zalloc((size_t)QD), *wo = zalloc((size_t)E);
    float *tk = global ? zalloc((size_t)(hp->conv * hp->n_head_kv)) : NULL, *tv = global ? zalloc((size_t)(hp->conv * hp->n_head_kv)) : NULL;
    float *k = sl->k + (size_t)pos * (size_t)KD, *v = sl->v + (size_t)pos * (size_t)KD;

    if (m->visit_fn) { /* the whole attention side there: in[] are the pre-controller inputs */
        float *in3 = zalloc((size_t)(3 * E));
        for (int j = 0; j < 3; j++)
            memcpy(in3 + (size_t)j * (size_t)E, in[j], (size_t)E * sizeof(float));
        prof_enter(P_ATTEND);
        if (m->visit_fn(m->visit_user, s, il, slot, pos, in3, msgs, tau, wo) != 0)
            g_mv_failed = 1;
        prof_leave();
        free(in3);
        prof_enter(P_GATE_O);
        pn_ik_conv(wo, L->post_conv, sl->ha, hp->conv, E, NULL, 0, a);
        prof_leave();
        TRACE("attn_out", slot, a, E);
        free(q), free(kp), free(vp), free(r), free(sink), free(o), free(gate), free(wo), free(tk), free(tv);
        return;
    }
    prof_enter(P_QKV);
    if (m->qkv_fn) { /* in[] are the pre-controller inputs: controllers, norms and projections there */
        float *in3 = zalloc((size_t)(3 * E));
        for (int j = 0; j < 3; j++)
            memcpy(in3 + (size_t)j * (size_t)E, in[j], (size_t)E * sizeof(float));
        if (m->qkv_fn(m->qkv_user, il, in3, msgs, q, kp, vp, r, sink, tk, tv) != 0)
            g_mv_failed = 1;
        free(in3);
    } else {
        mv(m, &L->wq, in[0], q);
        mv(m, &L->wk, in[1], kp);
        mv(m, &L->wv, in[2], vp);
        mv(m, &L->wrel, in[0], r);
        if (global) {
            mv(m, &L->wk_dyn, in[1], tk);
            mv(m, &L->wv_dyn, in[2], tv);
        }
    }
    prof_leave();
    prof_enter(P_KV_OPS);
    if (g_shadow && hp->conv > 1) { /* the k / v conv histories before this position's (the kind-8 forms) */
        const size_t hn = (size_t)(hp->conv - 1) * (size_t)KD;

        if (!g_sh_hkv)
            g_sh_hkv = zalloc(2 * hn);
        memcpy(g_sh_hkv, sl->hk, hn * sizeof(float));
        memcpy(g_sh_hkv + hn, sl->hv, hn * sizeof(float));
    }
    pn_ik_conv(kp, L->k_conv, sl->hk, hp->conv, KD, tk, hp->n_head_kv, k);
    pn_ik_conv(vp, L->v_conv, sl->hv, hp->conv, KD, tv, hp->n_head_kv, v);
    for (int h = 0; h < hp->n_head; h++) {
        pn_ik_clip(q + h * hd, L->q_clip + h * hd, hd, hp->qk_clip);
        pn_ik_clip(r + h * hp->n_rel, L->rel_clip + h * hp->n_rel, hp->n_rel, hp->rel_clip);
    }
    for (int g = 0; g < hp->n_head_kv; g++) {
        pn_ik_clip(k + g * hd, NULL, hd, hp->qk_clip);
        pn_ik_rmsnorm(v + g * hd, NULL, hd, hp->eps, v + g * hd);
    }
    if (global) {
        for (int i = 0; i < QD; i++)
            q[i] *= tau;
        for (int i = 0; i < NR; i++)
            r[i] *= tau;
    }
    TRACE("Qcur", slot, q, QD);
    TRACE("Kcur", slot, k, KD);
    TRACE("Vcur", slot, v, KD);
    TRACE("Rcur", slot, r, NR);
    prof_leave();
    prof_enter(P_QKV);
    if (!m->qkv_fn)
        mv(m, &L->wsink, in[0], sink);
    prof_leave();
    if (m->attn_fn) { /* attention, gate and the output projection on the backend */
        prof_enter(P_ATTEND);
        if (m->attn_fn(m->attn_user, s, il, slot, pos, in[0], q, r, sink, k, v, wo) != 0)
            g_mv_failed = 1;
        prof_leave();
        prof_enter(P_GATE_O);
        pn_ik_conv(wo, L->post_conv, sl->ha, hp->conv, E, NULL, 0, a);
        prof_leave();
        TRACE("attn_out", slot, a, E);
        free(q), free(kp), free(vp), free(r), free(sink), free(o), free(gate), free(wo), free(tk), free(tv);
        return;
    }
    prof_enter(P_ATTEND);
    if (m->probe_attn)
        attend_probe(m, L, il, sl, pos, q, r, sink, o);
    else if (m->attn_bf16)
        attend_floor(m, L, il, sl, pos, q, r, sink, o);
    else
        attend(m, L, il, sl, pos, q, r, sink, o);
    prof_leave();
    TRACE("kqv_out", slot, o, QD);
    prof_enter(P_GATE_O);
    mv(m, &L->wgate, in[0], gate);
    if (g_shadow)
        shadow_attn(m, L, il, sl, pos, tau, msgs, q, r, sink, gate, o);
    if (m->attn_bf16 & PN_IK_ATTN_BF16_GATE)
        for (int i = 0; i < QD; i++)
            o[i] = bf16f(bf16f(sigmoidf(gate[i])) * o[i]);
    else
        for (int i = 0; i < QD; i++)
            o[i] *= sigmoidf(gate[i]);
    mv(m, &L->wo, o, wo);
    pn_ik_conv(wo, L->post_conv, sl->ha, hp->conv, E, NULL, 0, a);
    prof_leave();
    TRACE("attn_out", slot, a, E);
    free(q), free(kp), free(vp), free(r), free(sink), free(o), free(gate), free(wo), free(tk), free(tv);
}

/* A balanced pairwise tree over x[0..n) in fp32. */
static float tree_sum(const float *x, int n) {
    if (n == 1)
        return x[0];
    return tree_sum(x, n / 2) + tree_sum(x + n / 2, n - n / 2);
}

/* The shadow's FFN depth mix (one query) of rows (oldest block first, then cur) under PN_IK_MIX_* `flags`, with
 * the FFN norm after it when `gamma` (no loop controller). PN_IK_MIX_CARD is depth_mix's card arithmetic (the
 * strict-FP copy, src/oracle/inkling2_mix_model.c: the card replays' reference); the fp32
 * forms are pn_ik_mix with one association changed; F64 is the reference. */
static void shadow_mix(const float *const *rows, int nr, const float *query, int E, unsigned flags, const float *gamma,
                       float eps, float *out) {
    float *st = zalloc((size_t)nr * (size_t)E), *t = zalloc((size_t)(E > nr ? E : nr));
    double *sd = calloc((size_t)nr * (size_t)E, sizeof(double)), w[MAX_BLOCKS + 1];

    if (!sd)
        abort();
    if (flags & PN_IK_MIX_CARD) {
        pn_ik_mix_model(rows, nr, query, 1, E, gamma, eps, (flags >> PN_IK_MIX_X_SHIFT) & FT_IKR_X_ALL, out);
        free(st), free(t), free(sd);
        return;
    }
    for (int r = 0; r < nr; r++) { /* row order: pn_ik_mix's (newest block, ..., oldest, cur) unless REV */
        const float *x = (flags & PN_IK_MIX_REV) || r == nr - 1 ? rows[r] : rows[nr - 2 - r];
        double ss = 0.0;

        for (int i = 0; i < E; i++)
            ss += (flags & PN_IK_MIX_F64) ? (double)x[i] * (double)x[i] : (double)(x[i] * x[i]);
        if (flags & PN_IK_MIX_F64) {
            const double inv = 1.0 / sqrt(ss / E + 1e-6);

            for (int i = 0; i < E; i++)
                sd[(size_t)r * (size_t)E + (size_t)i] = (double)x[i] * inv;
        } else {
            const float inv = 1.0f / sqrtf((float)(ss / E) + 1e-6f);

            for (int i = 0; i < E; i++)
                st[(size_t)r * (size_t)E + (size_t)i] = x[i] * inv;
        }
    }
    {
        double mx = -DBL_MAX, sum = 0.0;
        float fs[MAX_BLOCKS + 1], fmx = -FLT_MAX;
        const float scale = 1.0f / sqrtf((float)E);

        for (int r = 0; r < nr; r++) {
            const float *x = st + (size_t)r * (size_t)E;
            float dot = 0.0f;

            if (flags & PN_IK_MIX_F64) {
                double d = 0.0;

                for (int i = 0; i < E; i++)
                    d += sd[(size_t)r * (size_t)E + (size_t)i] * (double)query[i];
                w[r] = d / sqrt((double)E);
                mx = fmax(mx, w[r]);
                continue;
            }
            if (flags & PN_IK_MIX_TREE) {
                for (int i = 0; i < E; i++)
                    t[i] = x[i] * query[i];
                dot = tree_sum(t, E);
            } else if (flags & PN_IK_MIX_BLK32) {
                for (int b = 0; b < E; b += 32) {
                    float part = 0.0f;

                    for (int i = b; i < b + 32 && i < E; i++)
                        part += x[i] * query[i];
                    dot += part;
                }
            } else {
                for (int i = 0; i < E; i++)
                    dot += x[i] * query[i];
            }
            fs[r] = dot;
            fmx = fmaxf(fmx, dot * scale);
        }
        if (flags & PN_IK_MIX_F64) {
            for (int r = 0; r < nr; r++)
                sum += (w[r] = exp(w[r] - mx));
            for (int r = 0; r < nr; r++)
                w[r] /= sum;
            for (int i = 0; i < E; i++) {
                double acc = 0.0;

                for (int r = 0; r < nr; r++)
                    acc += w[r] * sd[(size_t)r * (size_t)E + (size_t)i];
                sd[i] = acc; /* row 0 is no longer read */
            }
            if (gamma) {
                double ss = 0.0;

                for (int i = 0; i < E; i++)
                    ss += sd[i] * sd[i];
                for (int i = 0; i < E; i++)
                    out[i] = (float)(sd[i] / sqrt(ss / E + (double)eps) * (double)gamma[i]);
            } else {
                for (int i = 0; i < E; i++)
                    out[i] = (float)sd[i];
            }
            free(st), free(t), free(sd);
            return;
        }
        for (int r = 0; r < nr; r++) { /* softmax_scaled's form */
            fs[r] = expf(fs[r] * scale - fmx);
            sum += fs[r];
        }
        for (int r = 0; r < nr; r++)
            fs[r] = (float)(fs[r] / sum);
        for (int i = 0; i < E; i++) {
            float acc = 0.0f;

            for (int r = 0; r < nr; r++)
                t[r] = fs[r] * st[(size_t)r * (size_t)E + (size_t)i];
            if (flags & PN_IK_MIX_TREE)
                acc = tree_sum(t, nr);
            else
                for (int r = 0; r < nr; r++)
                    acc += t[r];
            out[i] = acc;
        }
        if (gamma)
            pn_ik_rmsnorm(out, gamma, E, eps, out);
    }
    free(st), free(t), free(sd);
}

/* pn_ik_control_form's matvec: the forward's own (the floor's rounding). */
static void shadow_mv(void *user, const pn_qweight *w, const float *x, float *y) {
    mv((const pn_ik_model *)user, w, x, y);
}

/* The router's top-k as moe() takes it, and every expert's selection key. */
static void shadow_select(const pn_ik_model *m, const pn_ik_layer *L, const float *x_in, int16_t *ids, float *sel) {
    const int E = m->hp.n_embd, n = m->hp.n_expert, k = m->hp.n_expert_used;
    float *x = zalloc((size_t)E);
    unsigned char *taken = calloc((size_t)n, 1);

    if (!taken)
        abort();
    memcpy(x, x_in, (size_t)E * sizeof(float));
    if (m->moe_bf16)
        bf16_all(x, E);
    pn_qmv(&L->router, x, sel);
    for (int e = 0; e < n; e++)
        sel[e] = sigmoidf(sel[e]) + (L->router_bias ? L->router_bias[e] : 0.0f);
    for (int t = 0; t < k; t++) {
        int best = -1;

        for (int e = 0; e < n; e++)
            if (!taken[e] && (best < 0 || sel[e] > sel[best]))
                best = e;
        if (best < 0)   /* k <= n: the loader checks it */
            abort();
        taken[best] = 1;
        ids[t] = (int16_t)best;
    }
    free(x), free(taken);
}

static int shadow_vindex(const char *name) {
    for (int vi = 0; vi < PN_IK_PROBE_NV; vi++)
        if (strcmp(pn_ik_probe_variants[vi].name, name) == 0)
            return vi;
    abort();
}

static int shadow_same_set(const int16_t *a, const int16_t *b, int k) {
    for (int t = 0; t < k; t++) {
        int in = 0;

        for (int u = 0; u < k; u++)
            in |= a[t] == b[u];
        if (!in)
            return 0;
    }
    return 1;
}

/* A kind-7 variant at the visit: the FFN mix of `rows` on the card (or ref64's router input), then the loop
 * controller and norm on the CPU, then the CPU's router and, with PN_IK_RP_ROUTE, the card's (its ids recorded).
 * g_sh_err[vi]: the mix output's elements not equal to its model's packed bf16 nearest-even (the card's packing), its
 * elements beyond one bf16 ulp of it (counts), 1 / 0 for the card router's set == the CPU's. A failed replay fails the
 * step. */
static void shadow_replay(const pn_ik_model *m, const pn_ik_layer *L, int il, int vi, const float *const *rows, int nr,
                          const float *msgs, float *x, int16_t *ids, float *sel) {
    const pn_ik_probe_variant *V = &pn_ik_probe_variants[vi];
    const int E = m->hp.n_embd, k = m->hp.n_expert_used;
    float *y = zalloc((size_t)E);
    int ok = 1, cid[64];

    g_sh_err[vi][0] = g_sh_err[vi][1] = g_sh_err[vi][2] = pn_f32_nan();
    if (!m->replay_mix || !m->replay_route) { /* no card (a CPU-only shadow): not run */
        for (int t = 0; t < k; t++)
            ids[t] = -1;
        free(y);
        return;
    }
    if (V->flags & (PN_IK_RP_MIX | PN_IK_RP_MIX32)) {
        const float *mo = g_sh_m + (size_t)shadow_vindex(V->flags & PN_IK_RP_MIX32 ? "mixc32" : "mixcard") * (size_t)E;
        int differ = 0, beyond = 0;

        ok = m->replay_mix(m->replay_user, il, rows, nr, !msgs, (V->flags & PN_IK_RP_MIX32) != 0, x) == 0;
        for (int i = 0; ok && i < E; i++) {
            const float b = bf16f(mo[i]);
            int ex;

            (void)frexpf(b, &ex);
            differ += x[i] != b;
            beyond += fabsf(x[i] - b) > (b == 0.0f ? 0.0f : ldexpf(1.0f, ex - 8));
        }
        if (ok) {
            g_sh_err[vi][0] = (float)differ; /* counts: exact (a share would be an inexact division here) */
            g_sh_err[vi][1] = (float)beyond;
        }
        memcpy(g_sh_m + (size_t)vi * (size_t)E, x, (size_t)E * sizeof(float));
        if (msgs) {
            control(m, L, 3, x, msgs + 3 * E, y);
            pn_ik_rmsnorm(y, L->ffn_norm, E, m->hp.eps, x);
        }
    } else {
        memcpy(x, g_sh_x, (size_t)E * sizeof(float));
    }
    memcpy(g_sh_x + (size_t)vi * (size_t)E, x, (size_t)E * sizeof(float));
    shadow_select(m, L, x, ids, sel);
    if (ok && (V->flags & PN_IK_RP_ROUTE)) {
        int16_t cpu[16];

        memcpy(cpu, ids, (size_t)k * sizeof(int16_t));
        memcpy(y, x, (size_t)E * sizeof(float));
        bf16_all(y, E);
        ok = m->replay_route(m->replay_user, il, y, cid) == 0;
        for (int t = 0; ok && t < k; t++) {
            ok = cid[t] >= 0 && cid[t] < m->hp.n_expert;
            ids[t] = (int16_t)cid[t];
        }
        if (ok)
            g_sh_err[vi][2] = (float)shadow_same_set(ids, cpu, k);
    }
    if (!ok) {
        for (int t = 0; t < k; t++)
            ids[t] = -1;
        g_mv_failed = 1;
    }
    free(y);
}

/* The rest of the visit to the router for every shadow variant; one record a visit:
 * int32 position, visit, layer, ip; then per variant int16 ids[k], float k-th key, best unchosen key,
 * score RMS, weight L1, output error, attention-contribution error, key RMS (the last five vs variant 0; a kind-7
 * variant's three error slots as shadow_replay's). A variant not run (shadow_skip) or a failed replay: ids -1, NaN. */
static void shadow_route(const pn_ik_model *m, const pn_ik_layer *L, int il, int ip, int pos, const float *cur,
                         const block_list *blocks, const float *msgs) {
    const int E = m->hp.n_embd, n = m->hp.n_expert, k = m->hp.n_expert_used;
    pn_ik_model plain = *m;
    float *a2 = zalloc((size_t)E), *x = zalloc((size_t)E), *y = zalloc((size_t)E);
    float *sel = zalloc((size_t)n * (size_t)PN_IK_PROBE_NV);
    int16_t ids[PN_IK_PROBE_NV][16];
    int32_t head[4];

    plain.moe_bf16 = 0, plain.dense_bf16 = 0, plain.attn_bf16 = 0;
    if (pos != g_sh_pos)
        g_sh_pos = pos, g_sh_visit = 0;
    head[0] = pos, head[1] = g_sh_visit++, head[2] = il, head[3] = ip;
    fwrite(head, sizeof head, 1, g_shadow);
    if (g_sh_fixcard < 0)
        for (int vi = 0; vi < PN_IK_PROBE_NV; vi++) {
            if (strcmp(pn_ik_probe_variants[vi].name, "fixcard") == 0)
                g_sh_fixcard = vi;
            if (strcmp(pn_ik_probe_variants[vi].name, "c3s") == 0)
                g_sh_c3s = vi;
        }
    if (!g_sh_x)
        g_sh_x = zalloc((size_t)PN_IK_PROBE_NV * (size_t)E), g_sh_m = zalloc((size_t)PN_IK_PROBE_NV * (size_t)E);
    for (int vi = 0; vi < PN_IK_PROBE_NV; vi++) {
        const pn_ik_probe_variant *V = &pn_ik_probe_variants[vi];
        const pn_ik_model *mm = V->kind == 2 ? &plain : m;
        const int src = V->kind == 4 || V->kind == 7 ? 0 : V->kind == 5 ? g_sh_fixcard : V->kind == 6 ? g_sh_c3s : vi;
        /* kind 8: its own attention, then mixc32's FFN mix and the FFN controller at form 0 */
        const unsigned mf = V->kind == 8 ? PN_IK_MIX_CARD | PN_IK_MIX_X(15) : V->flags;
        const float *av = g_sh_a + (size_t)src * (size_t)E;
        const float *rows[MAX_BLOCKS + 1];

        if (shadow_skip(vi)) {
            for (int t = 0; t < k; t++)
                ids[vi][t] = -1;
            continue;
        }
        for (int i = 0; i < E; i++)
            a2[i] = ip % m->hp.block == 0 ? av[i] : cur[i] + av[i];
        for (int r = 0; r < blocks->n; r++)
            rows[r] = blocks->v[r];
        rows[blocks->n] = a2;
        if (V->kind == 7) {
            shadow_replay(m, L, il, vi, rows, blocks->n + 1, msgs, x, ids[vi], sel + (size_t)vi * (size_t)n);
            continue;
        }
        if (V->kind >= 4) {
            shadow_mix(rows, blocks->n + 1, L->ffn_query, E, mf, msgs ? NULL : L->ffn_norm, m->hp.eps, x);
            if (mf & PN_IK_MIX_BF16)
                bf16_all(x, E);
            memcpy(g_sh_m + (size_t)vi * (size_t)E, x, (size_t)E * sizeof(float));
        } else {
            pn_ik_mix((const float *const *)blocks->v, blocks->n, a2, L->ffn_query, 1, E, x);
        }
        if (msgs && (mf & PN_IK_MIX_CTL)) { /* the controller + norm under a card form (build 19) */
            pn_ik_control_form(L, E, m->hp.gate_rank, m->hp.eps, x, msgs + 3 * E,
                               (mf >> PN_IK_MIX_CF_SHIFT) & PN_IK_CF_ALL, shadow_mv, (void *)mm, y);
            memcpy(x, y, (size_t)E * sizeof(float));
        } else {
            if (msgs) {
                control(mm, L, 3, x, msgs + 3 * E, y);
                memcpy(x, y, (size_t)E * sizeof(float));
            }
            if (V->kind < 4 || msgs)
                pn_ik_rmsnorm(x, L->ffn_norm, E, m->hp.eps, x);
        }
        memcpy(g_sh_x + (size_t)vi * (size_t)E, x, (size_t)E * sizeof(float));
        shadow_select(mm, L, x, ids[vi], sel + (size_t)vi * (size_t)n);
    }
    for (int vi = 0; vi < PN_IK_PROBE_NV; vi++) {
        const float *sv = sel + (size_t)vi * (size_t)n, *a0 = g_sh_a, *av = g_sh_a + (size_t)vi * (size_t)E;
        const float *x0 = g_sh_x, *xv = g_sh_x + (size_t)vi * (size_t)E;
        float rec[7], next = -FLT_MAX;
        double da = 0.0, na = 0.0, dk = 0.0;

        if (ids[vi][0] < 0) {
            for (int i = 0; i < 7; i++)
                rec[i] = pn_f32_nan();
            fwrite(ids[vi], sizeof(int16_t), (size_t)k, g_shadow);
            fwrite(rec, sizeof rec, 1, g_shadow);
            continue;
        }
        for (int e = 0; e < n; e++) {
            int in = 0;

            for (int t = 0; t < k; t++)
                in |= ids[vi][t] == e;
            if (!in)
                next = fmaxf(next, sv[e]);
            dk += (double)(sv[e] - sel[e]) * (double)(sv[e] - sel[e]);
        }
        /* the attention contribution's error, or for a mix variant the router input's (vs ref64's) */
        for (int i = 0; i < E; i++)
            if (pn_ik_probe_variants[vi].kind >= 4)
                da += (double)(xv[i] - x0[i]) * (double)(xv[i] - x0[i]), na += (double)x0[i] * (double)x0[i];
            else
                da += (double)(av[i] - a0[i]) * (double)(av[i] - a0[i]), na += (double)a0[i] * (double)a0[i];
        rec[0] = sv[ids[vi][k - 1]], rec[1] = next;
        rec[2] = g_sh_err[vi][0], rec[3] = g_sh_err[vi][1], rec[4] = g_sh_err[vi][2];
        rec[5] = na > 0.0 ? (float)sqrt(da / na) : 0.0f, rec[6] = (float)sqrt(dk / (double)n);
        fwrite(ids[vi], sizeof(int16_t), (size_t)k, g_shadow);
        fwrite(rec, sizeof rec, 1, g_shadow);
    }
    free(a2), free(x), free(y), free(sel);
}

/* One layer visit: physical layer il, cache slot `slot`, position in the stack ip; msgs [4][E] or NULL.
 * 0, or -1 when the MoE backend failed. */
static int layer_visit(const pn_ik_model *m, int il, int slot, int ip, pn_ik_state *s, float tau, float *cur,
                       block_list *blocks, const float *msgs) {
    const pn_ik_layer *L = &m->layers[il];
    const int E = m->hp.n_embd;
    float *in[3] = {zalloc((size_t)E), zalloc((size_t)E), zalloc((size_t)E)};
    float *a = zalloc((size_t)E), *x = zalloc((size_t)E), *y = zalloc((size_t)E), *yc = zalloc((size_t)E);
    pn_ik_slot *sl = &s->slots[slot];
    int rc;

    prof_enter(P_ATTN_IN);
    if (m->qkv_fn || m->visit_fn)
        attn_mix(m, L, il, cur, blocks, in);
    else
        attn_inputs(m, L, il, cur, blocks, msgs, in);
    prof_leave();
    attention(m, s, L, il, slot, sl, s->n_pos, tau, in, msgs, a);
    prof_enter(P_FFN_IN);
    if (ip % m->hp.block == 0) {
        blocks_push(blocks, cur, E);
    } else {
        for (int i = 0; i < E; i++)
            a[i] = cur[i] + a[i];
    }
    TRACE("ffn_inp", slot, a, E);
    depth_mix(m, blocks, a, L->ffn_query, 1, m->mix_card && !msgs ? L->ffn_norm : NULL, x);
    if (msgs && m->ffn_fn) { /* the FFN controller + norm there; the MoE backend reads its own input */
        if (m->ffn_fn(m->ffn_user, il, x, msgs + 3 * E) != 0)
            g_mv_failed = 1;
    } else {
        if (msgs) {
            control(m, L, 3, x, msgs + 3 * E, y);
            memcpy(x, y, (size_t)E * sizeof(float));
        }
        if (!m->mix_card || msgs)
            pn_ik_rmsnorm(x, L->ffn_norm, E, m->hp.eps, x);
    }
    if (g_shadow)
        shadow_route(m, L, il, ip, s->n_pos, cur, blocks, msgs);
    prof_leave();
    prof_enter(P_MOE);
    rc = moe(m, L, il, slot, x, y);
    prof_leave();
    prof_enter(P_FFN_OUT);
    if (rc == 0) {
        pn_ik_conv(y, L->ffn_conv, sl->hf, m->hp.conv, E, NULL, 0, yc);
        TRACE("ffn_out", slot, yc, E);
        for (int i = 0; i < E; i++)
            cur[i] = a[i] + yc[i];
        TRACE("l_out", slot, cur, E);
    }
    prof_leave();
    free(in[0]), free(in[1]), free(in[2]), free(a), free(x), free(y), free(yc);
    return rc;
}

/* The final logit softcap (none at 0). */
static float softcap(const pn_ik_hparams *hp, float x) {
    return hp->softcap != 0.0f ? tanhf(x * (1.0f / hp->softcap)) * hp->softcap : x;
}

static void embed_row(const pn_qweight *w, int token, float *out) {
    pn_dequantize((const unsigned char *)w->data + (size_t)token * w->row_stride, out, (size_t)w->cols, w->type);
}

int pn_ik_step(const pn_ik_model *m, pn_ik_state *s, int token, float *logits) {
    const pn_ik_hparams *hp = &m->hp;
    const int E = hp->n_embd, start = hp->core_start, end = hp->core_end;
    block_list blocks = {0}, prelude_blocks = {0}, bank = {0};
    float *cur, *prelude, *bank_out, *msgs, *out, *full;
    float tau;
    int rc = 0;

    if (s->n_pos >= s->ctx || token < 0 || token >= hp->vocab_padded)
        return -1;
    g_mv_failed = 0;
    cur = zalloc((size_t)E), prelude = zalloc((size_t)E), bank_out = zalloc((size_t)E);
    msgs = zalloc((size_t)(PN_IK_CTRL * E)), out = zalloc((size_t)E), full = zalloc((size_t)hp->vocab_padded);
    prof_enter(P_EMBED);
    embed_row(&m->embed, token, cur);
    pn_ik_rmsnorm(cur, m->embed_norm, E, hp->eps, cur);
    prof_leave();
    tau = (float)(s->n_pos + 1) * (1.0f / (float)hp->log_floor);
    tau = hp->log_alpha * logf(fmaxf(tau, 1.0f)) + 1.0f;
    if (m->token_fn) { /* every visit on the backend; the head below */
        prof_enter(P_ATTEND);
        rc = m->token_fn(m->token_user, s, cur, tau, out);
        prof_leave();
        goto head;
    }
    for (int il = 0; il < start && rc == 0; il++)
        rc = layer_visit(m, il, il, il, s, tau, cur, &blocks, NULL);
    memcpy(prelude, cur, (size_t)E * sizeof(float));
    blocks_copy(&prelude_blocks, &blocks, 0, E);
    for (int pass = 0; pass < hp->passes && rc == 0; pass++) {
        if (pass > 0) {
            blocks_copy(&bank, &blocks, prelude_blocks.n + 1, E);
            memcpy(bank_out, cur, (size_t)E * sizeof(float));
            memcpy(cur, prelude, (size_t)E * sizeof(float));
            blocks_copy(&blocks, &prelude_blocks, 0, E);
        }
        for (int ip = start; ip < end && rc == 0; ip++) {
            const int slot = pass == 0 ? ip : hp->n_layer + (pass - 1) * (end - start) + (ip - start);
            if (pass > 0)
                depth_mix(m, &bank, bank_out, m->layers[ip].msg_query, PN_IK_CTRL, NULL, msgs);
            rc = layer_visit(m, ip, slot, ip, s, tau, cur, &blocks, pass > 0 ? msgs : NULL);
        }
    }
    for (int il = end; il < hp->n_layer && rc == 0; il++)
        rc = layer_visit(m, il, il, il, s, tau, cur, &blocks, NULL);
    if (rc == 0)
        depth_mix(m, &blocks, cur, m->out_query, 1, m->out_norm, out);
head:
    rc |= -g_mv_failed;
    if (rc == 0) {
        prof_enter(P_HEAD);
        TRACE("result_norm", -1, out, E);
        if (m->head_fn && m->head_topn > 0 && m->head_topn <= PN_IK_HEAD_MAX_N) {
            int ids[PN_IK_HEAD_MAX_N];
            float vals[PN_IK_HEAD_MAX_N];

            if (m->head_fn(m->head_user, out, m->head_topn, ids, vals) != 0) {
                g_mv_failed = 1;
            } else {
                for (int i = 0; i < hp->vocab; i++)
                    logits[i] = pn_f32_neg_inf();
                for (int t = 0; t < m->head_topn; t++)
                    if (ids[t] >= 0 && ids[t] < hp->vocab)
                        logits[ids[t]] = softcap(hp, vals[t]);
            }
        } else {
            mv(m, &m->output, out, full);
            for (int i = 0; i < hp->vocab; i++)
                logits[i] = softcap(hp, full[i]);
        }
        prof_leave();
        if (g_mv_failed)
            rc = -1;
        else
            s->n_pos++;
    }
    blocks_free(&blocks), blocks_free(&prelude_blocks), blocks_free(&bank);
    free(cur), free(prelude), free(bank_out), free(msgs), free(out), free(full);
    return rc;
}
