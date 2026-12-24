/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_tt.c
 * @brief  Inkling 2 Mini on one p150: the MoE backend on the card (see inkling2_tt.h).
 * @status New 2026-12-16: the MoE on the card; the dense matmuls with PN_IK_TT_DENSE.
 * @issues See inkling2_tt.h.
 * @todo   None
 */
#ifdef USE_TT

#include "inkling2_tt.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "../accel/tt/pn_tt_device.h"
#include "../accel/tt/pn_tt_ikattn.h"
#include "../accel/tt/pn_tt_moe.h"

#define IK_TT_TILE 32
#define IK_TT_TILE_BYTES 2048u
#define IK_TT_MAX_DENSE 1024
/* Dense weights with fewer K tiles stay on the host: the loop controllers' gain / forget (Kt 2) would set the
 * residency's one prefetch depth to 2 (the Kt gcd); with them off the card it is 8 (gcd 24). */
#define IK_TT_DENSE_MIN_KT 8u

typedef struct {
    const void *data; /* the model's pn_qweight data: the key */
    pn_tt_weight w;
} ik_tt_dense;

struct pn_ik_tt {
    pn_ik_model *m;
    pn_tt_device *device;
    pn_tt_moe_router router[PN_IK_MAX_LAYERS];
    pn_tt_moe_stack gate_up[PN_IK_MAX_LAYERS], down[PN_IK_MAX_LAYERS];
    pn_tt_activation normed, act, scaled, out;
    float *act_host, *scaled_host, *ones;
    int card_scale;        /* PN_IK_TT_SCALE: A = act x scale strip on the card, not staged on the host: 1 nearest-even
                            * (pn_tt_mul_rne), 2 the packer's rounding (pn_tt_mul) */
    int scale_check;       /* PN_IK_TT_SCALE_CHECK: the card's scale strip and A vs the host staging, every visit */
    uint64_t chk_n, chk_eq, chk_dn, chk_up, chk_other, chk_w_eq, chk_w_n;
    uint64_t chk_ties, chk_up_tie, chk_eq_tie; /* exact fp32 products halfway between two bf16 */
    uint64_t visits;
    double link_s, card_s; /* host wall: transfers + host staging, and the awaited card descriptors */
    double slot_s, act_s, stage_s, out_s; /* link_s by step: slot read, act down, host A + upload, out down */
    ik_tt_dense *dense;    /* PN_IK_TT_DENSE */
    int n_dense;
    float *dense_out;      /* the padded output row */
    uint64_t dense_calls;
    double dense_s;
    double dense_up_s, dense_disp_s, dense_rb_s; /* dense_s by phase (the device's own counters) */
    /* PN_IK_TT_HEAD: the head's input and logit strips, its weight, and the top-N's count / host wall */
    int head;
    uint32_t head_tiles, head_pad; /* the top-N's tiles: the real vocabulary's, and the padding ids in the last */
    pn_tt_weight head_w;
    pn_tt_activation head_in, logits;
    int head_check;        /* PN_IK_TT_HEAD_CHECK: every top-N against the whole row read back */
    float *head_row;
    uint64_t head_calls, chk_head_n, chk_head_bad;
    double head_s;
    /* pn_ik_tt_attention: every visit's attention, gate and output projection on the card */
    pn_tt_ikattn *attn;
    const void *attn_seq;     /* the sequence the card's caches hold */
    int attn_pos;             /* its next position */
    pn_tt_weight w_gate[PN_IK_MAX_LAYERS], w_o[PN_IK_MAX_LAYERS];
    pn_tt_activation qa, q_view, aux_view, att_out, gin, gate, scratch, gated, wo_out;
    int gate_fuse;            /* sigmoid(gate) x attention in ikattn's last step (PN_IK_TT_GATE_FUSE=0: two eltwise) */
    float *aux_host, *aux_logical, *q_host; /* the plain attention's uploads, hi / lo (ft_tt_op_ikattn.h) */
    uint64_t attn_calls;
    double attn_s;
    /* pn_ik_tt_projections: the controllers, attention norms, projections and the FFN controller on the card */
    int proj;
    int normed_ready;         /* the FFN hook left the MoE's input on the card */
    pn_tt_norm_constants n_unit, n_attn[PN_IK_MAX_LAYERS][3], n_ffn[PN_IK_MAX_LAYERS];
    pn_tt_weight w_proj[PN_IK_MAX_LAYERS][7];  /* q, k, v, rel, sink, k_dyn, v_dyn (absent: tile_cols 0) */
    pn_tt_weight w_down[PN_IK_MAX_LAYERS][PN_IK_CTRL], w_gain[PN_IK_MAX_LAYERS][PN_IK_CTRL],
        w_forget[PN_IK_MAX_LAYERS][PN_IK_CTRL];
    pn_tt_activation in_s[3], msg_s, g, g0, g1, d, gain, forget, xs, ys, ctl, nrm[3], o_s[7];
    /* the whole visit on the card (pn_ik_tt_attention with pre): the raw projections, one strip */
    int attn_pre;
    pn_tt_activation raw, raw_view[7];
    pn_tt_ikattn_raw raw_layout;
    uint64_t proj_calls, ffn_calls;
    double proj_s, ffn_s;
};

static double ik_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* bf16 of v, round to nearest even (the down input's staging: the router strip's values). */
static float ik_bf16(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &b, sizeof(v));
    return v;
}

static uint32_t ik_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

/* PN_IK_TT_SCALE_CHECK: the card's scale strip (one value a rank) against bf16(slot weight), and the card's A
 * against the host staging bf16(act x bf16(w)), counted by bf16 ulp: equal, one below (toward zero), one above,
 * other. NULL, or the failed step. */
static const char *ik_tt_scale_check(pn_ik_tt *t, const float *weight) {
    const int k = t->m->hp.n_expert_used, F = t->m->hp.expert_ff;
    const uint32_t n = (uint32_t)(k * F);
    float *strip = t->scaled_host; /* scratch: the strip, then the card's A */

    if (pn_tt_activation_download(t->device, &t->act, t->act_host, n) != 0)
        return "check act down";
    if (pn_tt_activation_download(t->device, pn_tt_moe_scale_strip(t->device), strip, n) != 0)
        return "check strip down";
    for (int r = 0; r < k; r++) {
        t->chk_w_n++;
        t->chk_w_eq += ik_bits(strip[r * F]) == ik_bits(ik_bf16(weight[r]));
    }
    if (pn_tt_activation_download(t->device, &t->scaled, strip, n) != 0)
        return "check A down";
    for (int r = 0; r < k; r++) {
        const float w = ik_bf16(weight[r]);

        for (int i = 0; i < F; i++) {
            const float exact = t->act_host[r * F + i] * w; /* bf16 x bf16: exact in fp32 */
            const float host = ik_bf16(exact), card = strip[r * F + i];
            const int tie = (ik_bits(exact) & 0xFFFFu) == 0x8000u;
            const int64_t d = (int64_t)(ik_bits(fabsf(card)) >> 16) - (int64_t)(ik_bits(fabsf(host)) >> 16);

            t->chk_n++;
            t->chk_ties += tie;
            if (ik_bits(card) == ik_bits(host)) {
                t->chk_eq++;
                t->chk_eq_tie += tie;
            }
            else if ((ik_bits(card) ^ ik_bits(host)) >> 31)
                t->chk_other++;
            else if (d == -1)
                t->chk_dn++;
            else if (d == 1) {
                t->chk_up++;
                t->chk_up_tie += tie;
            }
            else
                t->chk_other++;
        }
    }
    return NULL;
}

static int ik_tt_moe(void *user, int il, int slot, const float *x, float *y, int *sel) {
    pn_ik_tt *t = user;
    const pn_ik_hparams *hp = &t->m->hp;
    const int k = hp->n_expert_used, F = hp->expert_ff, E = hp->n_embd;
    uint32_t index[64];
    float weight[64];
    double t0 = ik_now(), t1, t1a, t1b, t2, t3;
    const char *step;

    (void)slot;
    if ((step = "upload", t->normed_ready ? 0 : pn_tt_activation_upload(t->device, &t->normed, x, (uint32_t)E)) != 0 ||
        (step = "route", pn_tt_moe_route(t->device, &t->router[il], &t->normed)) != 0 ||
        (step = "gate/up", pn_tt_moe_gate_up_act(t->device, &t->gate_up[il], &t->normed, &t->act)) != 0 ||
        (step = "gate/up await", pn_tt_moe_await(t->device)) != 0)
        goto fail;
    t->normed_ready = 0;
    t1 = ik_now();
    if ((step = "read slot", pn_tt_moe_read_slot(t->device, index, weight)) != 0)
        goto fail;
    t1a = ik_now();
    if (t->card_scale) { /* the router's scale strip holds bf16(w x T2) per rank */
        for (int r = 0; r < k; r++) {
            if (index[r] >= (uint32_t)hp->n_expert) {
                step = "slot index";
                goto fail;
            }
            sel[r] = (int)index[r];
        }
        t1b = t1a; /* no act down: the multiply is charged to the A step */
        if ((step = "scale", (t->card_scale == 2 ? pn_tt_mul : pn_tt_mul_rne)(t->device, &t->act,
                                                                             pn_tt_moe_scale_strip(t->device),
                                                                             &t->scaled)) != 0)
            goto fail;
        if (t->scale_check && (step = ik_tt_scale_check(t, weight)) != NULL)
            goto fail;
        t2 = ik_now();
        goto down;
    }
    if ((step = "download act", pn_tt_activation_download(t->device, &t->act, t->act_host, (uint32_t)(k * F))) != 0)
        goto fail;
    t1b = ik_now();
    for (int r = 0; r < k; r++) {
        const float w = ik_bf16(weight[r]); /* w x T2, folded by the router */

        if (index[r] >= (uint32_t)hp->n_expert) {
            step = "slot index";
            goto fail;
        }
        sel[r] = (int)index[r];
        for (int i = 0; i < F; i++)
            t->scaled_host[r * F + i] = ik_bf16(t->act_host[r * F + i] * w);
    }
    if ((step = "upload A", pn_tt_activation_upload(t->device, &t->scaled, t->scaled_host, (uint32_t)(k * F))) != 0)
        goto fail;
    t2 = ik_now();
down:
    if ((step = "down", pn_tt_moe_down(t->device, &t->down[il], &t->scaled, &t->out)) != 0 ||
        (step = "down await", pn_tt_moe_await(t->device)) != 0)
        goto fail;
    t3 = ik_now();
    if ((step = "download out", pn_tt_activation_download(t->device, &t->out, y, (uint32_t)E)) != 0)
        goto fail;
    t->visits++;
    t->card_s += (t1 - t0) + (t3 - t2);
    t->link_s += (t2 - t1) + (ik_now() - t3);
    t->slot_s += t1a - t1;
    t->act_s += t1b - t1a;
    t->stage_s += t2 - t1b;
    t->out_s += ik_now() - t3;
    return 0;
fail:
    fprintf(stderr, "inkling2_tt: layer %d: step '%s' failed\n", il, step);
    return -1;
}

/* PN_IK_TT_DENSE: y = W x on the card for a dense weight the artifact holds; 1 for any other (the CPU runs it). */
static int ik_tt_mv(void *user, const pn_qweight *w, const float *x, float *y) {
    pn_ik_tt *t = user;
    const double t0 = ik_now();
    double up0, disp0, rb0, up1, disp1, rb1;

    for (int i = 0; i < t->n_dense; i++) {
        if (t->dense[i].data != w->data)
            continue;
        pn_tt_device_phase_seconds(t->device, &up0, &disp0, &rb0);
        if (pn_tt_matvec(t->device, &t->dense[i].w, x, t->dense_out) != 0) {
            fprintf(stderr, "inkling2_tt: a dense matvec [%d x %d] failed on the card\n", w->rows, w->cols);
            return -1;
        }
        pn_tt_device_phase_seconds(t->device, &up1, &disp1, &rb1);
        t->dense_up_s += up1 - up0;
        t->dense_disp_s += disp1 - disp0;
        t->dense_rb_s += rb1 - rb0;
        memcpy(y, t->dense_out, (size_t)w->rows * sizeof(float));
        t->dense_calls++;
        t->dense_s += ik_now() - t0;
        return 0;
    }
    return 1;
}

/* PN_IK_TT_HEAD_CHECK: the pairs against the row they came from: each value is its id's, best first with the lowest
 * id on a tie, and nothing outside them beats the last. The bad pairs + misses, counted. */
static void ik_tt_head_check(pn_ik_tt *t, int n, const int *ids, const float *vals) {
    const int V = t->m->hp.vocab;
    const float last = vals[n - 1];
    unsigned char *in = calloc((size_t)V, 1);
    uint64_t bad = 0;

    if (!in || pn_tt_activation_download(t->device, &t->logits, t->head_row, t->head_w.out_features) != 0) {
        free(in);
        t->chk_head_bad++;
        return;
    }
    for (int i = 0; i < n; i++) {
        bad += ik_bits(t->head_row[ids[i]]) != ik_bits(vals[i]);
        bad += i > 0 && (vals[i] > vals[i - 1] || (vals[i] == vals[i - 1] && ids[i] < ids[i - 1]));
        in[ids[i]] = 1;
    }
    for (int v = 0; v < V; v++)
        bad += !in[v] && (t->head_row[v] > last || (t->head_row[v] == last && v < ids[n - 1]));
    t->chk_head_n++;
    t->chk_head_bad += bad != 0;
    free(in);
}

/* PN_IK_TT_HEAD: logits = W_out x on the card, its exact top-n there; only the pairs come back. The top-N runs
 * over the real vocabulary's tiles (the padding rows past them never compete) and asks for the last tile's padding
 * ids more, which are dropped here. */
static int ik_tt_head(void *user, const float *x, int n, int *ids, float *vals) {
    pn_ik_tt *t = user;
    const uint32_t ask = (uint32_t)n + t->head_pad;
    uint32_t idx[PN_IK_HEAD_MAX_N], got = 0;
    float v[PN_IK_HEAD_MAX_N];
    const double t0 = ik_now();
    int kept = 0;

    if (n <= 0 || ask > PN_IK_HEAD_MAX_N ||
        pn_tt_activation_upload(t->device, &t->head_in, x, (uint32_t)t->m->hp.n_embd) != 0 ||
        pn_tt_matvec_resident(t->device, &t->head_w, &t->head_in, &t->logits) != 0 ||
        pn_tt_topk(t->device, &t->logits, ask, idx, v, &got) != 0 || got != ask) {
        fprintf(stderr, "inkling2_tt: the head's top-%d failed on the card\n", n);
        return -1;
    }
    for (uint32_t i = 0; i < got && kept < n; i++)
        if (idx[i] < (uint32_t)t->m->hp.vocab) {
            ids[kept] = (int)idx[i];
            vals[kept++] = v[i];
        }
    if (kept != n) {
        fprintf(stderr, "inkling2_tt: the head's top-%d came back with %d real ids\n", n, kept);
        return -1;
    }
    if (t->head_check)
        ik_tt_head_check(t, n, ids, vals);
    t->head_calls++;
    t->head_s += ik_now() - t0;
    return 0;
}

int pn_ik_tt_dense_row(pn_ik_tt *t, float *out, int n) {
    const pn_ik_hparams *hp = t ? &t->m->hp : NULL;

    /* whole tiles cross: the padded row, then its first `n` */
    if (!t || !t->head || n != hp->vocab ||
        pn_tt_activation_download(t->device, &t->logits, t->head_row, t->head_w.out_features) != 0)
        return -1;
    for (int i = 0; i < n; i++)
        out[i] = hp->softcap != 0.0f ? tanhf(t->head_row[i] * (1.0f / hp->softcap)) * hp->softcap : t->head_row[i];
    return 0;
}

/* `n` tiles of `a` from tile `first`, the same bank (a one-strip view). */
static pn_tt_activation ik_tt_view(const pn_tt_activation *a, uint32_t first, uint32_t n) {
    pn_tt_activation v = *a;

    v.address += first * IK_TT_TILE_BYTES;
    v.replica_count = 1u;
    v.replica_bank[0] = v.bank;
    v.replica_address[0] = v.address;
    v.tile_count = n;
    return v;
}

/* One loop controller on the card: out = (cur - tanh(F d) cur) + tanh(G d) msg, d = Down [rms(cur); rms(msg)]; cur
 * and msg already on the card. */
static const char *ik_tt_control(pn_ik_tt *t, int il, int c, const pn_tt_activation *cur,
                                 const pn_tt_activation *msg, const pn_tt_activation *out) {
    if (pn_tt_rms_norm(t->device, &t->n_unit, cur, &t->g0) != 0 || pn_tt_rms_norm(t->device, &t->n_unit, msg, &t->g1) != 0)
        return "control norms";
    if (pn_tt_matvec_resident(t->device, &t->w_down[il][c], &t->g, &t->d) != 0)
        return "control down";
    if (pn_tt_matvec_enqueue(t->device, &t->w_gain[il][c], &t->d, &t->gain) != 0 ||
        pn_tt_matvec_enqueue(t->device, &t->w_forget[il][c], &t->d, &t->forget) != 0 ||
        pn_tt_matvec_flush(t->device) != 0)
        return "control gain / forget";
    if (pn_tt_one_minus_tanh_mul(t->device, &t->forget, cur, &t->xs) != 0 ||
        pn_tt_tanh_mul(t->device, &t->gain, msg, &t->ys) != 0 || pn_tt_add(t->device, &t->xs, &t->ys, out) != 0)
        return "control gates";
    return NULL;
}

/* pn_ik_tt_projections: the visit's three mixed inputs (and messages) up; the controllers, the attention norms
 * (attn_norm on a sliding-window layer, q / k / v norms on a global one) and every projection on the card; only the
 * projections' rows come back. nrm[0] stays as the gate's input. */
/* The controllers, the attention norms and the projections of one visit into `dst` [7] (q, k, v, rel, sink,
 * k_dyn, v_dyn), all on the card, flushed. NULL, or the failed step. */
static const char *ik_tt_project(pn_ik_tt *t, int il, const float *in3, const float *msgs, const pn_tt_activation *dst) {
    const pn_ik_hparams *hp = &t->m->hp;
    const int E = hp->n_embd, swa = hp->is_swa[il], roles = (swa && !msgs) ? 1 : 3;
    static const int input_of[7] = {0, 1, 2, 0, 0, 1, 2};
    const char *step = NULL;

    for (int j = 0; j < roles && !step; j++) {
        const pn_tt_activation *src = &t->in_s[j];

        if (pn_tt_activation_upload(t->device, &t->in_s[j], in3 + (size_t)j * (size_t)E, (uint32_t)E) != 0)
            step = "input up";
        else if (msgs) {
            if (pn_tt_activation_upload(t->device, &t->msg_s, msgs + (size_t)j * (size_t)E, (uint32_t)E) != 0)
                step = "message up";
            else if ((step = ik_tt_control(t, il, j, &t->in_s[j], &t->msg_s, &t->ctl)) == NULL)
                src = &t->ctl;
        }
        if (!step && pn_tt_rms_norm(t->device, &t->n_attn[il][swa ? 0 : j], src, &t->nrm[j]) != 0)
            step = "attention norm";
    }
    for (int w = 0; w < 7 && !step; w++) {
        const pn_tt_activation *in = &t->nrm[roles == 1 ? 0 : input_of[w]];

        if (t->w_proj[il][w].tile_cols && pn_tt_matvec_enqueue(t->device, &t->w_proj[il][w], in, &dst[w]) != 0)
            step = "projection";
    }
    if (!step && pn_tt_matvec_flush(t->device) != 0)
        step = "projections";
    return step;
}

static int ik_tt_qkv(void *user, int il, const float *in3, const float *msgs, float *q, float *kp, float *vp,
                     float *r, float *sink, float *tk, float *tv) {
    pn_ik_tt *t = user;
    const pn_ik_hparams *hp = &t->m->hp;
    float *out[7] = {q, kp, vp, r, sink, tk, tv};
    const int rows[7] = {hp->n_head * hp->head_dim, hp->n_head_kv * hp->head_dim, hp->n_head_kv * hp->head_dim,
                         hp->n_head * hp->n_rel, hp->n_head, hp->conv * hp->n_head_kv, hp->conv * hp->n_head_kv};
    const double t0 = ik_now();
    const char *step = ik_tt_project(t, il, in3, msgs, t->o_s);

    for (int w = 0; w < 7 && !step; w++)
        if (t->w_proj[il][w].tile_cols &&
            pn_tt_activation_download(t->device, &t->o_s[w], t->dense_out, t->w_proj[il][w].out_features) != 0)
            step = "projection down";
        else if (t->w_proj[il][w].tile_cols)
            memcpy(out[w], t->dense_out, (size_t)rows[w] * sizeof(float));
    if (step) {
        fprintf(stderr, "inkling2_tt: layer %d: projections step '%s' failed\n", il, step);
        return -1;
    }
    t->proj_calls++;
    t->proj_s += ik_now() - t0;
    return 0;
}

/* pn_ik_tt_projections, a loop visit's FFN side: the controller and the FFN norm, into the MoE's input strip. */
static int ik_tt_ffn(void *user, int il, const float *x, const float *msg) {
    pn_ik_tt *t = user;
    const int E = t->m->hp.n_embd;
    const double t0 = ik_now();
    const char *step = NULL;

    if (pn_tt_activation_upload(t->device, &t->in_s[0], x, (uint32_t)E) != 0 ||
        pn_tt_activation_upload(t->device, &t->msg_s, msg, (uint32_t)E) != 0)
        step = "up";
    else if ((step = ik_tt_control(t, il, 3, &t->in_s[0], &t->msg_s, &t->ctl)) == NULL &&
             pn_tt_rms_norm(t->device, &t->n_ffn[il], &t->ctl, &t->normed) != 0)
        step = "ffn norm";
    if (step) {
        fprintf(stderr, "inkling2_tt: layer %d: FFN controller step '%s' failed\n", il, step);
        return -1;
    }
    t->normed_ready = 1;
    t->ffn_calls++;
    t->ffn_s += ik_now() - t0;
    return 0;
}

/* pn_ik_tt_attention with pre: the whole attention side of a visit on the card. The projections land in the raw
 * strip, ikattn_pre does the convs / clips / norms / cache / ring and the attention, then the gate and W_o: only
 * W_o's row comes back. */
static int ik_tt_visit(void *user, const void *seq, int il, int slot, int pos, const float *in3, const float *msgs,
                       float tau, float *wo) {
    pn_ik_tt *t = user;
    const int E = t->m->hp.n_embd;
    const double t0 = ik_now();
    const char *step;

    if (seq != t->attn_seq) {
        if (pos != 0) {
            fprintf(stderr, "inkling2_tt: a second sequence at position %d: the card holds one sequence's caches\n",
                    pos);
            return -1;
        }
        t->attn_seq = seq;
    }
    if ((step = ik_tt_project(t, il, in3, msgs, t->raw_view)) == NULL) {
        if (t->gate_fuse && pn_tt_matvec_resident(t->device, &t->w_gate[il], &t->nrm[0], &t->gate) != 0)
            step = "gate";
        else if (pn_tt_ikattn_run_pre(t->attn, (uint32_t)slot, (uint32_t)il, (uint32_t)pos, &t->raw, &t->raw_layout,
                                      !t->m->hp.is_swa[il], tau, t->gate_fuse ? &t->gate : NULL, &t->att_out) != 0)
            step = "attention";
        else if (!t->gate_fuse && pn_tt_matvec_resident(t->device, &t->w_gate[il], &t->nrm[0], &t->gate) != 0)
            step = "gate";
        else if (!t->gate_fuse && pn_tt_sigmoid_mul(t->device, &t->gate, &t->att_out, &t->scratch, &t->gated) != 0)
            step = "sigmoid gate";
        else if (pn_tt_matvec_resident(t->device, &t->w_o[il], t->gate_fuse ? &t->att_out : &t->gated,
                                       &t->wo_out) != 0)
            step = "output projection";
        else if (pn_tt_activation_download(t->device, &t->wo_out, wo, (uint32_t)E) != 0)
            step = "out down";
    }
    if (step) {
        fprintf(stderr, "inkling2_tt: layer %d slot %d position %d: visit step '%s' failed\n", il, slot, pos, step);
        return -1;
    }
    t->attn_calls++;
    t->attn_s += ik_now() - t0;
    return 0;
}

int pn_ik_tt_projections(pn_ik_tt *t) {
    const pn_ik_hparams *hp = &t->m->hp;
    const uint32_t ET = (uint32_t)(hp->n_embd / IK_TT_TILE);
    static const char *const proj[7] = {"attn_q", "attn_k", "attn_v", "attn_rel", "attn_sink_proj",
                                        "attn_k_conv_proj", "attn_v_conv_proj"};
    static const char *const ctrl[PN_IK_CTRL] = {"q", "k", "v", "ffn"};
    float *ones;
    char n[96];
    int rc = 0;

    if (!t || !t->attn || !pn_tt_device_oncard(t->device, PN_TT_ONCARD_NORM)) {
        fprintf(stderr, "inkling2_tt: the projections on the card need the attention there and the norm family\n");
        return -1;
    }
    ones = malloc((size_t)hp->n_embd * sizeof(float));
    if (!ones)
        return -1;
    for (int i = 0; i < hp->n_embd; i++)
        ones[i] = 1.0f;
    rc |= pn_tt_norm_constants_upload(t->device, ones, (uint32_t)hp->n_embd, 1e-6f, &t->n_unit);
    free(ones);
    for (int il = 0; il < hp->n_layer && rc == 0; il++) {
        const pn_ik_layer *L = &t->m->layers[il];

        if (hp->is_swa[il])
            rc |= pn_tt_norm_constants_upload(t->device, L->attn_norm, (uint32_t)hp->n_embd, hp->eps, &t->n_attn[il][0]);
        else {
            rc |= pn_tt_norm_constants_upload(t->device, L->q_norm, (uint32_t)hp->n_embd, hp->eps, &t->n_attn[il][0]);
            rc |= pn_tt_norm_constants_upload(t->device, L->k_norm, (uint32_t)hp->n_embd, hp->eps, &t->n_attn[il][1]);
            rc |= pn_tt_norm_constants_upload(t->device, L->v_norm, (uint32_t)hp->n_embd, hp->eps, &t->n_attn[il][2]);
        }
        rc |= pn_tt_norm_constants_upload(t->device, L->ffn_norm, (uint32_t)hp->n_embd, hp->eps, &t->n_ffn[il]);
        for (int w = 0; w < 7; w++) {
            snprintf(n, sizeof n, "blk.%d.%s.weight", il, proj[w]);
            if (pn_tt_device_find_weight(t->device, n, &t->w_proj[il][w]) != 0)
                memset(&t->w_proj[il][w], 0, sizeof(t->w_proj[il][w]));
        }
        if (!t->w_proj[il][0].tile_cols || !t->w_proj[il][1].tile_cols || !t->w_proj[il][2].tile_cols ||
            !t->w_proj[il][3].tile_cols || !t->w_proj[il][4].tile_cols ||
            (!hp->is_swa[il] && (!t->w_proj[il][5].tile_cols || !t->w_proj[il][6].tile_cols))) {
            fprintf(stderr, "inkling2_tt: layer %d: a projection is not on the card\n", il);
            return -1;
        }
        if (il < hp->core_start || il >= hp->core_end)
            continue;
        for (int c = 0; c < PN_IK_CTRL && rc == 0; c++) {
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_down.weight", il, ctrl[c]);
            rc |= pn_tt_device_find_weight(t->device, n, &t->w_down[il][c]);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_gain.weight", il, ctrl[c]);
            rc |= pn_tt_device_stage_weight_kpad(t->device, n, IK_TT_DENSE_MIN_KT, &t->w_gain[il][c]);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_forget.weight", il, ctrl[c]);
            rc |= pn_tt_device_stage_weight_kpad(t->device, n, IK_TT_DENSE_MIN_KT, &t->w_forget[il][c]);
        }
    }
    for (int j = 0; j < 3 && rc == 0; j++)
        rc |= pn_tt_activation_alloc(t->device, ET, &t->in_s[j]) | pn_tt_activation_alloc(t->device, ET, &t->nrm[j]);
    rc |= pn_tt_activation_alloc(t->device, ET, &t->msg_s) | pn_tt_activation_alloc(t->device, 2u * ET, &t->g) |
          pn_tt_activation_alloc(t->device, IK_TT_DENSE_MIN_KT, &t->d) | pn_tt_activation_alloc(t->device, ET, &t->gain) |
          pn_tt_activation_alloc(t->device, ET, &t->forget) | pn_tt_activation_alloc(t->device, ET, &t->xs) |
          pn_tt_activation_alloc(t->device, ET, &t->ys) | pn_tt_activation_alloc(t->device, ET, &t->ctl);
    for (int w = 0; w < 7 && rc == 0; w++)
        rc |= pn_tt_activation_alloc(t->device, t->w_proj[hp->n_layer - 1][w].tile_cols
                                                    ? t->w_proj[hp->n_layer - 1][w].tile_cols
                                                    : t->w_proj[hp->core_start][w].tile_cols ? t->w_proj[hp->core_start][w].tile_cols : 1u,
                                     &t->o_s[w]);
    if (rc != 0) {
        fprintf(stderr, "inkling2_tt: the projections' weights or strips did not place\n");
        return -1;
    }
    t->g0 = ik_tt_view(&t->g, 0u, ET);
    t->g1 = ik_tt_view(&t->g, ET, ET);
    t->proj = 1;
    if (t->attn_pre) { /* q | k | v | rel | sink | k_dyn | v_dyn in one strip, each projection's tiles */
        uint32_t tiles[7], at = 0u;

        for (int w = 0; w < 7; w++)
            tiles[w] = t->o_s[w].tile_count;
        for (int w = 0; w < 7; w++)
            at += tiles[w];
        if (pn_tt_activation_alloc(t->device, at, &t->raw) != 0)
            return -1;
        at = 0u;
        for (int w = 0; w < 7; w++) {
            t->raw_view[w] = ik_tt_view(&t->raw, at, tiles[w]);
            at += tiles[w];
        }
        t->raw_layout.k = tiles[0];
        t->raw_layout.v = tiles[0] + tiles[1];
        t->raw_layout.r = tiles[0] + tiles[1] + tiles[2];
        t->raw_layout.sink = t->raw_layout.r + tiles[3];
        t->raw_layout.tk = t->raw_layout.sink + tiles[4];
        t->raw_layout.tv = t->raw_layout.tk + tiles[5];
        t->m->visit_fn = ik_tt_visit;
        t->m->visit_user = t;
        t->m->ffn_fn = ik_tt_ffn;
        t->m->ffn_user = t;
        pn_tt_device_report_dram(t->device, "inkling2 visit on the card armed");
        return 0;
    }
    t->m->qkv_fn = ik_tt_qkv;
    t->m->qkv_user = t;
    t->m->ffn_fn = ik_tt_ffn;
    t->m->ffn_user = t;
    pn_tt_device_report_dram(t->device, "inkling2 projections armed");
    return 0;
}

/* PN_IK_TT_ATTN_CHECK=1: the attention output read back and its non-finite values counted (the first visit with
 * any is named). 0, or -1 (the read failed). */
static int ik_tt_attn_check(pn_ik_tt *t, int il, int slot, int pos) {
    static int on = -1, named;
    const int QD = t->m->hp.n_head * t->m->hp.head_dim;
    int bad = 0;

    if (on < 0)
        on = getenv("PN_IK_TT_ATTN_CHECK") != NULL;
    if (!on)
        return 0;
    if (pn_tt_activation_download(t->device, &t->att_out, t->dense_out, (uint32_t)QD) != 0)
        return -1;
    for (int i = 0; i < QD; i++)
        bad += !(t->dense_out[i] == t->dense_out[i]) || t->dense_out[i] > 1e30f || t->dense_out[i] < -1e30f;
    if (bad && !named++)
        fprintf(stderr, "inkling2_tt: attention check: layer %d slot %d position %d: %d of %d values non-finite\n",
                il, slot, pos, bad, QD);
    return 0;
}

/* pn_ik_tt_attention: q (x 1/sqrt(head_dim) in fp32) and the aux operand (sinks, relative queries) up as hi / lo, K / V
 * rows into the slot's cache, W_gate in0, the biased + sinked attention with sigmoid(gate) fused into its last step,
 * W_o: only W_o's row comes back. */
static int ik_tt_attn(void *user, const void *seq, int il, int slot, int pos, const float *in0, const float *q,
                      const float *r, const float *sink, const float *k, const float *v, float *wo) {
    pn_ik_tt *t = user;
    const pn_ik_hparams *hp = &t->m->hp;
    const int QD = hp->n_head * hp->head_dim, E = hp->n_embd, NR = hp->n_head * hp->n_rel;
    const double t0 = ik_now();
    const char *step;

    if (seq != t->attn_seq) { /* one sequence's caches at a time: a new one starts at position 0 */
        if (pos != 0) {
            fprintf(stderr, "inkling2_tt: a second sequence at position %d: the card holds one sequence's caches\n",
                    pos);
            return -1;
        }
        t->attn_seq = seq;
    }
    {
        const int hd = hp->head_dim, AT = (int)t->aux_view.tile_count / 2;
        const float scale = 1.0f / sqrtf((float)hd);

        for (int h = 0; h < hp->n_head; h++)
            for (int e = 0; e < hd; e++)
                pn_tt_ikattn_hilo(q[h * hd + e] * scale, &t->q_host[(size_t)h * 2 * hd + e],
                           &t->q_host[(size_t)h * 2 * hd + hd + e]);
        memset(t->aux_logical, 0, (size_t)AT * IK_TT_TILE * sizeof(float));
        memcpy(t->aux_logical, sink, (size_t)hp->n_head * sizeof(float));
        memcpy(t->aux_logical + IK_TT_TILE, r, (size_t)NR * sizeof(float));
        for (int i = 0; i < AT; i++) /* logical tile i: tile 2i its hi, 2i + 1 its lo */
            for (int c = 0; c < IK_TT_TILE; c++)
                pn_tt_ikattn_hilo(t->aux_logical[i * IK_TT_TILE + c], &t->aux_host[(2 * i) * IK_TT_TILE + c],
                           &t->aux_host[(2 * i + 1) * IK_TT_TILE + c]);
    }
    if ((step = "q up", pn_tt_activation_upload(t->device, &t->q_view, t->q_host, (uint32_t)(2 * QD))) != 0 ||
        (step = "aux up", pn_tt_activation_upload(t->device, &t->aux_view, t->aux_host,
                                                  t->aux_view.tile_count * IK_TT_TILE)) != 0 ||
        (step = "kv append", pn_tt_ikattn_append(t->attn, (uint32_t)slot, (uint32_t)pos, k, v)) != 0 ||
        (step = "gate input up", t->proj ? 0 : pn_tt_activation_upload(t->device, &t->gin, in0, (uint32_t)E)) != 0 ||
        (step = "gate", pn_tt_matvec_resident(t->device, &t->w_gate[il], t->proj ? &t->nrm[0] : &t->gin,
                                              &t->gate)) != 0 ||
        (step = "attention", pn_tt_ikattn_run(t->attn, (uint32_t)slot, (uint32_t)il, (uint32_t)pos, &t->q_view,
                                              &t->aux_view, t->gate_fuse ? &t->gate : NULL, &t->att_out)) != 0 ||
        (step = "attention check", ik_tt_attn_check(t, il, slot, pos)) != 0 ||
        (step = "sigmoid gate", t->gate_fuse ? 0 : pn_tt_sigmoid_mul(t->device, &t->gate, &t->att_out, &t->scratch,
                                                                     &t->gated)) != 0 ||
        (step = "output projection", pn_tt_matvec_resident(t->device, &t->w_o[il], t->gate_fuse ? &t->att_out
                                                                                                 : &t->gated,
                                                           &t->wo_out)) != 0 ||
        (step = "out down", pn_tt_activation_download(t->device, &t->wo_out, wo, (uint32_t)E)) != 0) {
        fprintf(stderr, "inkling2_tt: layer %d slot %d position %d: attention step '%s' failed\n", il, slot, pos,
                step);
        return -1;
    }
    t->attn_calls++;
    t->attn_s += ik_now() - t0;
    return 0;
}

int pn_ik_tt_attention(pn_ik_tt *t, int ctx, int pre) {
    const pn_ik_hparams *hp = &t->m->hp;
    const uint32_t QT = (uint32_t)(hp->n_head * hp->head_dim / IK_TT_TILE), ET = (uint32_t)(hp->n_embd / IK_TT_TILE);
    const uint32_t AT = 1u + (uint32_t)((hp->n_head * hp->n_rel + IK_TT_TILE - 1) / IK_TT_TILE);
    pn_tt_ikattn_layer layers[PN_IK_MAX_LAYERS];
    char n[96];

    if (!t || ctx <= 0 || !t->n_dense || !t->card_scale || hp->n_rel != 16 || hp->n_head > 32 ||
        (hp->n_head * hp->head_dim) % IK_TT_TILE) {
        fprintf(stderr, "inkling2_tt: attention on the card needs the dense weights and the card scale "
                        "(PN_IK_TT_SCALE), a 16-wide relative bias and <= 32 heads\n");
        return -1;
    }
    for (int il = 0; il < hp->n_layer; il++) {
        const pn_ik_layer *L = &t->m->layers[il];

        layers[il].rel_bias = L->rel_bias;
        layers[il].rel_rows = (uint32_t)L->rel_rows;
        layers[il].window = hp->is_swa[il] ? (uint32_t)hp->swa : 0u;
        layers[il].k_conv = L->k_conv;
        layers[il].v_conv = L->v_conv;
        layers[il].q_clip = L->q_clip;
        layers[il].rel_clip_scale = L->rel_clip;
        layers[il].qk_clip = hp->qk_clip;
        layers[il].rel_clip = hp->rel_clip;
        layers[il].eps = hp->eps;
        snprintf(n, sizeof n, "blk.%d.attn_gate.weight", il);
        if (pn_tt_device_find_weight(t->device, n, &t->w_gate[il]) != 0)
            return fprintf(stderr, "inkling2_tt: %s is not on the card\n", n), -1;
        snprintf(n, sizeof n, "blk.%d.attn_output.weight", il);
        if (pn_tt_device_find_weight(t->device, n, &t->w_o[il]) != 0)
            return fprintf(stderr, "inkling2_tt: %s is not on the card\n", n), -1;
    }
    t->aux_host = calloc((size_t)2u * AT * IK_TT_TILE, sizeof(float));
    t->aux_logical = calloc((size_t)AT * IK_TT_TILE, sizeof(float));
    t->q_host = calloc((size_t)2u * QT * IK_TT_TILE, sizeof(float));
    if (!t->aux_host || !t->aux_logical || !t->q_host || pn_tt_activation_alloc(t->device, 2u * (QT + AT), &t->qa) != 0 ||
        pn_tt_activation_alloc(t->device, QT, &t->att_out) != 0 || pn_tt_activation_alloc(t->device, ET, &t->gin) != 0 ||
        pn_tt_activation_alloc(t->device, QT, &t->gate) != 0 || pn_tt_activation_alloc(t->device, QT, &t->scratch) != 0 ||
        pn_tt_activation_alloc(t->device, QT, &t->gated) != 0 || pn_tt_activation_alloc(t->device, ET, &t->wo_out) != 0)
        return -1;
    t->q_view = ik_tt_view(&t->qa, 0u, 2u * QT);       /* a head: its hi tiles, then its lo */
    t->aux_view = ik_tt_view(&t->qa, 2u * QT, 2u * AT); /* hi / lo pairs */
    t->attn = pn_tt_ikattn_arm(t->device, (uint32_t)hp->n_head, (uint32_t)hp->n_head_kv, (uint32_t)hp->head_dim,
                               (uint32_t)ctx, (uint32_t)hp->n_slot, layers, (uint32_t)hp->n_layer, pre);
    if (!t->attn)
        return -1;
    t->attn_pre = pre;
    { /* the gate fused into the attention's last step (fp32), unless PN_IK_TT_GATE_FUSE=0 */
        const char *fuse = getenv("PN_IK_TT_GATE_FUSE");

        t->gate_fuse = !(fuse && strcmp(fuse, "0") == 0);
    }
    if (!pre) { /* with pre the whole visit is installed by pn_ik_tt_projections */
        t->m->attn_fn = ik_tt_attn;
        t->m->attn_user = t;
    }
    pn_tt_device_report_dram(t->device, "inkling2 attention armed");
    return 0;
}

/* The artifact's resident twin of the model weight `q` named `name`; refused unless the shape agrees. */
static int ik_tt_bind_dense(pn_ik_tt *t, const char *name, const pn_qweight *q) {
    pn_tt_weight w;

    if (!q->data || pn_tt_device_find_weight(t->device, name, &w) != 0)
        return 0; /* not on the card: the CPU keeps it */
    if (t->n_dense == IK_TT_MAX_DENSE || (int)w.in_features != q->cols || (int)w.out_features < q->rows ||
        (int)w.out_features - q->rows >= IK_TT_TILE) {
        fprintf(stderr, "inkling2_tt: %s is [%u x %u] on the card, [%d x %d] in the model\n", name, w.out_features,
                w.in_features, q->rows, q->cols);
        return -1;
    }
    t->dense[t->n_dense].data = q->data;
    t->dense[t->n_dense++].w = w;
    return 0;
}

static int ik_tt_bind_all_dense(pn_ik_tt *t) {
    const pn_ik_model *m = t->m;
    static const char *ctrl[PN_IK_CTRL] = {"q", "k", "v", "ffn"};
    char n[128];
    int bad = 0;

    bad |= ik_tt_bind_dense(t, "output.weight", &m->output);
    if (t->n_dense && t->dense[t->n_dense - 1].data == m->output.data)
        t->head_w = t->dense[t->n_dense - 1].w;
    for (int il = 0; il < m->hp.n_layer; il++) {
        const pn_ik_layer *L = &m->layers[il];
        const struct {
            const char *suffix;
            const pn_qweight *q;
        } one[] = {{"attn_q", &L->wq},       {"attn_k", &L->wk},
                   {"attn_v", &L->wv},       {"attn_output", &L->wo},
                   {"attn_gate", &L->wgate}, {"attn_sink_proj", &L->wsink},
                   {"attn_rel", &L->wrel},   {"attn_k_conv_proj", &L->wk_dyn},
                   {"attn_v_conv_proj", &L->wv_dyn}};

        for (size_t i = 0; i < sizeof(one) / sizeof(one[0]); i++) {
            snprintf(n, sizeof n, "blk.%d.%s.weight", il, one[i].suffix);
            bad |= ik_tt_bind_dense(t, n, one[i].q);
        }
        if (il < m->hp.core_start || il >= m->hp.core_end)
            continue;
        for (int c = 0; c < PN_IK_CTRL; c++) {
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_down.weight", il, ctrl[c]);
            bad |= ik_tt_bind_dense(t, n, &L->ctrl_down[c]);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_gain.weight", il, ctrl[c]);
            bad |= ik_tt_bind_dense(t, n, &L->ctrl_gain[c]);
            snprintf(n, sizeof n, "blk.%d.loop_%s_ctrl_forget.weight", il, ctrl[c]);
            bad |= ik_tt_bind_dense(t, n, &L->ctrl_forget[c]);
        }
    }
    return bad ? -1 : 0;
}

/* The on-card families this run asks for: PN_IK_TT_SCALE the elementwise one (the one width k x expert tiles,
 * the down input's scale multiply), PN_IK_TT_HEAD the top-N over the `vocab_tiles` logit row; the others stay
 * off. Asked for and not armed is a refusal. */
static int ik_tt_arm_oncard(pn_ik_tt *t, uint32_t scale_tiles, uint32_t gate_tiles, uint32_t hidden_tiles,
                            uint32_t vocab_tiles) {
    const uint32_t counts[3] = {scale_tiles, gate_tiles, hidden_tiles};
    static const pn_tt_oncard_op off[] = {PN_TT_ONCARD_ATTENTION, PN_TT_ONCARD_GDN};

    for (size_t i = 0; i < sizeof(off) / sizeof(off[0]); i++)
        pn_tt_device_oncard_default(t->device, off[i], false);
    pn_tt_device_oncard_default(t->device, PN_TT_ONCARD_SWIGLU, t->card_scale != 0);
    /* the norms and the residual adds with the dense weights (the projections' controllers and norms) */
    pn_tt_device_oncard_default(t->device, PN_TT_ONCARD_NORM, gate_tiles != 0);
    pn_tt_device_oncard_default(t->device, PN_TT_ONCARD_RESIDUAL, gate_tiles != 0);
    pn_tt_device_oncard_default(t->device, PN_TT_ONCARD_TOPK, t->head != 0);
    if (pn_tt_device_arm_oncard(t->device, hidden_tiles, counts, gate_tiles ? 3u : 1u, t->head ? vocab_tiles : 0u) != 0)
        return -1;
    if (t->card_scale && !pn_tt_device_oncard(t->device, PN_TT_ONCARD_SWIGLU)) {
        fprintf(stderr, "inkling2_tt: PN_IK_TT_SCALE: the elementwise residency did not arm (PN_TT_CORE_ELTWISE: a "
                        "free core)\n");
        return -1;
    }
    if (t->head && !pn_tt_device_oncard(t->device, PN_TT_ONCARD_TOPK)) {
        fprintf(stderr, "inkling2_tt: PN_IK_TT_HEAD: the top-N residency did not arm (PN_TT_CORE_SAMPLE: a free "
                        "core)\n");
        return -1;
    }
    return 0;
}

/* Router + side block (bias; T2, T13 of an NVFP4 layer, 1.0 on an MXFP8 one) and the two expert stacks of il. */
static int ik_tt_place_layer(pn_ik_tt *t, int il, int *format) {
    const pn_ik_layer *L = &t->m->layers[il];
    char router[96], gate_up[96], down[96];

    snprintf(router, sizeof router, "blk.%d.ffn_gate_inp.weight", il);
    snprintf(gate_up, sizeof gate_up, "blk.%d.ffn_gate_up_exps.weight", il);
    snprintf(down, sizeof down, "blk.%d.ffn_down_exps.weight", il);
    *format = pn_tt_moe_expert_format(t->device, gate_up);
    if (*format < 0 || pn_tt_moe_expert_format(t->device, down) != *format) {
        fprintf(stderr, "inkling2_tt: layer %d: the experts are neither NVFP4 nor MXFP8 stacks\n", il);
        return -1;
    }
    if (*format == (int)PN_TT_MOE_FORMAT_NVFP4 && (!L->gate_up_t || !L->down_t)) {
        fprintf(stderr, "inkling2_tt: layer %d: NVFP4 experts without their T tables\n", il);
        return -1;
    }
    if (pn_tt_moe_place_router_sigmoid(t->device, router, L->router_bias ? L->router_bias : t->ones + t->m->hp.n_expert,
                                       L->down_t ? L->down_t : t->ones, L->gate_up_t ? L->gate_up_t : t->ones,
                                       &t->router[il]) != 0)
        return -1;
    return *format == (int)PN_TT_MOE_FORMAT_MXFP8
               ? pn_tt_moe_place_mxfp8_experts(t->device, gate_up, down, &t->gate_up[il], &t->down[il])
               : pn_tt_moe_place_nvfp4_experts(t->device, gate_up, down, &t->gate_up[il], &t->down[il]);
}

pn_ik_tt *pn_ik_tt_open(pn_ik_model *m, const char *fttw, unsigned flags) {
    const pn_ik_hparams *hp = &m->hp;
    const uint32_t E_tiles = (uint32_t)(hp->expert_ff / IK_TT_TILE), H_tiles = (uint32_t)(hp->n_embd / IK_TT_TILE);
    pn_ik_tt *t = calloc(1, sizeof(*t));
    pn_tt_moe_shape shape;
    uint32_t nv_stride = 0, mx_stride = 0;
    float scale = hp->route_scale;
    double t0 = ik_now();

    if (!t || !fttw || hp->n_embd % IK_TT_TILE || hp->expert_ff % IK_TT_TILE ||
        hp->n_expert_used > (int)PN_TT_MOE_MAX_K)
        goto fail;
    t->m = m;
    t->act_host = calloc((size_t)(hp->n_expert_used * hp->expert_ff), sizeof(float));
    t->scaled_host = calloc((size_t)(hp->n_expert_used * hp->expert_ff), sizeof(float));
    t->ones = calloc((size_t)(2 * hp->n_expert), sizeof(float)); /* ones, then zeros (a missing bias) */
    if (!t->act_host || !t->scaled_host || !t->ones)
        goto fail;
    for (int e = 0; e < hp->n_expert; e++)
        t->ones[e] = 1.0f;
    /* This model's transport defaults, measured bit-exact and fastest: streaming card reads, 84 register windows
     * (the MoE + dense members' working set). An operator's own value wins (FT_TT_STREAM_READS=0 turns it off). */
    setenv("FT_TT_STREAM_READS", "1", 0);
    setenv("FT_TT_UDRV_REGISTER_WINDOWS", "84", 0);
    if (pn_tt_device_open(0, &t->device) != 0 || !t->device) {
        fprintf(stderr, "inkling2_tt: cannot open the card\n");
        goto fail;
    }
    if (flags & PN_IK_TT_DENSE)
        pn_tt_device_set_dense_min_kt(t->device, IK_TT_DENSE_MIN_KT);
    if (pn_tt_device_open_artifact(t->device, fttw) != 0) {
        fprintf(stderr, "inkling2_tt: cannot open the card or the artifact %s\n", fttw);
        goto fail;
    }
    if (flags & PN_IK_TT_DENSE) { /* the dense load first: the MoE block's entries are left to it */
        pn_tt_moe_defer_weights(t->device, true);
        t->dense = calloc(IK_TT_MAX_DENSE, sizeof(*t->dense));
        t->dense_out = calloc((size_t)hp->vocab_padded + IK_TT_TILE, sizeof(float));
        if (!t->dense || !t->dense_out || pn_tt_device_place_artifact(t->device) != 0 ||
            ik_tt_bind_all_dense(t) != 0) {
            fprintf(stderr, "inkling2_tt: the dense weights could not be placed or bound\n");
            goto fail;
        }
    }
    for (int il = 0; il < hp->n_layer; il++) {
        int format;
        uint32_t *stride;

        if (ik_tt_place_layer(t, il, &format) != 0) {
            fprintf(stderr, "inkling2_tt: layer %d could not be placed\n", il);
            goto fail;
        }
        stride = format == (int)PN_TT_MOE_FORMAT_MXFP8 ? &mx_stride : &nv_stride;
        if (*stride && *stride != t->gate_up[il].stride) {
            fprintf(stderr, "inkling2_tt: layer %d: expert stride %u differs from the block's %u\n", il,
                    t->gate_up[il].stride, *stride);
            goto fail;
        }
        *stride = t->gate_up[il].stride;
    }
    memset(&shape, 0, sizeof(shape));
    shape.hidden_tiles = H_tiles;
    shape.experts = (uint32_t)hp->n_expert;
    shape.k = (uint32_t)hp->n_expert_used;
    shape.expert_tiles = E_tiles;
    shape.stride = nv_stride;
    shape.format = PN_TT_MOE_FORMAT_NVFP4;
    memcpy(&shape.route_scale, &scale, sizeof(scale));
    shape.mx_stride = mx_stride;
    if (!nv_stride || pn_tt_moe_arm(t->device, &shape) != 0) {
        fprintf(stderr, "inkling2_tt: the MoE block did not arm\n");
        goto fail;
    }
    /* PN_IK_TT_SCALE, default 1: the nearest-even multiply on the card (the host staging exactly); =plain: the
     * packer-rounded one, the red (it differs on ties); =0: staged on the host. */
    {
        const char *scale = getenv("PN_IK_TT_SCALE");

        if (!scale || strcmp(scale, "0") != 0)
            t->card_scale = scale && strcmp(scale, "plain") == 0 ? 2 : 1;
    }
    t->scale_check = t->card_scale && getenv("PN_IK_TT_SCALE_CHECK") != NULL;
    if ((flags & PN_IK_TT_HEAD) && t->head_w.out_features) {
        t->head = 1;
        t->head_check = getenv("PN_IK_TT_HEAD_CHECK") != NULL;
        t->head_row = calloc((size_t)hp->vocab_padded + IK_TT_TILE, sizeof(float));
        if (!t->head_row || pn_tt_activation_alloc(t->device, H_tiles, &t->head_in) != 0 ||
            pn_tt_activation_alloc(t->device, t->head_w.out_features / IK_TT_TILE, &t->logits) != 0)
            goto fail;
    } else if (flags & PN_IK_TT_HEAD) {
        fprintf(stderr, "inkling2_tt: PN_IK_TT_HEAD: the head weight is not on the card (needs PN_IK_TT_DENSE)\n");
        goto fail;
    }
    t->head_tiles = (uint32_t)(hp->vocab + IK_TT_TILE - 1) / IK_TT_TILE;
    t->head_pad = t->head_tiles * IK_TT_TILE - (uint32_t)hp->vocab;
    if ((t->card_scale || t->head) &&
        ik_tt_arm_oncard(t, shape.k * E_tiles, t->n_dense ? (uint32_t)(hp->n_head * hp->head_dim / IK_TT_TILE) : 0u,
                         H_tiles, t->head_tiles) != 0)
        goto fail;
    if (pn_tt_activation_alloc(t->device, H_tiles, &t->normed) != 0 ||
        pn_tt_activation_alloc(t->device, shape.k * E_tiles, &t->act) != 0 ||
        pn_tt_activation_alloc(t->device, shape.k * E_tiles, &t->scaled) != 0 ||
        pn_tt_activation_alloc(t->device, H_tiles, &t->out) != 0)
        goto fail;
    m->moe_fn = ik_tt_moe;
    m->moe_user = t;
    if (t->n_dense) {
        m->mv_fn = ik_tt_mv;
        m->mv_user = t;
    }
    if (t->head) {
        m->head_fn = ik_tt_head;
        m->head_user = t;
    }
    fprintf(stderr, "inkling2_tt: %d layers placed, MoE block ARMED on %u members (NVFP4 stride %u, MXFP8 stride %u), "
                    "%d dense weights on the card, %.1f s\n",
            hp->n_layer, pn_tt_moe_member_count(t->device), nv_stride, mx_stride, t->n_dense, ik_now() - t0);
    pn_tt_device_report_dram(t->device, "inkling2 loaded"); /* what is left for KV and a hot set */
    return t;
fail:
    pn_ik_tt_close(t);
    return NULL;
}

void pn_ik_tt_close(pn_ik_tt *t) {
    if (!t)
        return;
    if (t->m && t->m->moe_user == t) {
        t->m->moe_fn = NULL;
        t->m->moe_user = NULL;
    }
    if (t->m && t->m->mv_user == t) {
        t->m->mv_fn = NULL;
        t->m->mv_user = NULL;
    }
    if (t->m && t->m->head_user == t) {
        t->m->head_fn = NULL;
        t->m->head_user = NULL;
    }
    if (t->m && t->m->attn_user == t) {
        t->m->attn_fn = NULL;
        t->m->attn_user = NULL;
    }
    if (t->m && t->m->qkv_user == t) {
        t->m->qkv_fn = NULL;
        t->m->qkv_user = NULL;
    }
    if (t->m && t->m->ffn_user == t) {
        t->m->ffn_fn = NULL;
        t->m->ffn_user = NULL;
    }
    if (t->m && t->m->visit_user == t) {
        t->m->visit_fn = NULL;
        t->m->visit_user = NULL;
    }
    pn_tt_ikattn_release(t->attn);
    if (t->device) {
        pn_tt_moe_release(t->device);
        pn_tt_device_close(t->device);
    }
    free(t->act_host);
    free(t->scaled_host);
    free(t->ones);
    free(t->dense);
    free(t->dense_out);
    free(t->head_row);
    free(t->aux_host);
    free(t->aux_logical);
    free(t->q_host);
    free(t);
}

void pn_ik_tt_report(const pn_ik_tt *t, double tokens) {
    if (!t || tokens <= 0.0)
        return;
    fprintf(stderr, "inkling2_tt: %llu visits, %.4f s/token card (route + gate/up + down awaited), %.4f s/token link "
                    "(slot, act down, A up, out down)\n",
            (unsigned long long)t->visits, t->card_s / tokens, t->link_s / tokens);
    fprintf(stderr, "inkling2_tt: link by step, s/token: slot %.4f, act down %.4f, A %s %.4f, out down %.4f\n",
            t->slot_s / tokens, t->act_s / tokens, t->card_scale ? "card multiply" : "staged + up", t->stage_s / tokens,
            t->out_s / tokens);
    if (t->scale_check)
        fprintf(stderr, "inkling2_tt: scale check: strip == bf16(w) %llu / %llu ranks; A %llu values: equal %llu, "
                        "1 ulp toward zero %llu, 1 ulp away %llu (%llu of them ties), other %llu; ties %llu (%llu equal)\n",
                (unsigned long long)t->chk_w_eq, (unsigned long long)t->chk_w_n, (unsigned long long)t->chk_n,
                (unsigned long long)t->chk_eq, (unsigned long long)t->chk_dn, (unsigned long long)t->chk_up,
                (unsigned long long)t->chk_up_tie, (unsigned long long)t->chk_other, (unsigned long long)t->chk_ties,
                (unsigned long long)t->chk_eq_tie);
    if (t->n_dense)
        fprintf(stderr, "inkling2_tt: %llu dense matvecs, %.4f s/token (host wall, upload + card + readback): upload "
                        "%.4f, dispatch %.4f, readback %.4f\n",
                (unsigned long long)t->dense_calls, t->dense_s / tokens, t->dense_up_s / tokens,
                t->dense_disp_s / tokens, t->dense_rb_s / tokens);
    if (t->head_calls)
        fprintf(stderr, "inkling2_tt: head on the card: %llu top-N, %.4f s/token (upload + matmul + top-N + pairs)%s\n",
                (unsigned long long)t->head_calls, t->head_s / tokens, t->head_check ? "" : "; unchecked");
    if (t->head_check)
        fprintf(stderr, "inkling2_tt: head check: %llu of %llu top-N disagree with the row read back\n",
                (unsigned long long)t->chk_head_bad, (unsigned long long)t->chk_head_n);
    if (t->attn_calls)
        fprintf(stderr, "inkling2_tt: attention on the card: %llu visits, %.4f s/token (q + aux up, KV rows, attention, "
                        "gate, sigmoid, W_o, out down)\n", (unsigned long long)t->attn_calls, t->attn_s / tokens);
    if (t->proj_calls)
        fprintf(stderr, "inkling2_tt: projections on the card: %llu visits %.4f s/token, %llu FFN controllers %.4f "
                        "s/token\n", (unsigned long long)t->proj_calls, t->proj_s / tokens,
                (unsigned long long)t->ffn_calls, t->ffn_s / tokens);
    pn_tt_ikattn_report(t->attn, tokens);
    pn_tt_moe_report(t->device, tokens);
}

#endif /* USE_TT */
