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

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../accel/tt/pn_tt_device.h"
#include "../accel/tt/pn_tt_dispatch.h"
#include "../accel/tt/pn_tt_ikattn.h"
#include "../accel/tt/pn_tt_ikres.h"
#include "../accel/tt/pn_tt_issue_census.h"
#include "../accel/tt/pn_tt_late_mirrors.h"
#include "../accel/tt/pn_tt_moe.h"
#include "../accel/tt/pn_tt_residency.h"
#include "../accel/tt/pn_tt_slot_ring.h"
#include "../accel/tt/pn_tt_replica_map.h"
#include "tt/ft_tt_op_vector.h"
#include "tt/tests/ft_tt_ikres_steps_model.h"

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

/* The census's roles (PN_IK_TT_CENSUS), each up to ik_cen_cap cores. */
enum { IK_CEN_IKRES, IK_CEN_IKATTN, IK_CEN_DENSE, IK_CEN_REDUCE, IK_CEN_ELTWISE, IK_CEN_ROUTER, IK_CEN_MOE, IK_CEN_ROLES };
#define IK_CEN_CORES (1 + 32 + 64 + 8 + 16 + 1 + 96)
static const uint32_t ik_cen_cap[IK_CEN_ROLES] = {1u, 32u, 64u, 8u, 16u, 1u, 96u};
static const char *const ik_cen_name[IK_CEN_ROLES] = {"ikres", "ikattn", "dense", "reduce", "eltw", "router", "moe"};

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
    int moe_bridge;        /* PN_IK_TT_MOE_BRIDGE (default on with the card scale): gate/up -> scale -> down handed off
                            * on the card, one await a visit (pn_tt_moe_bridge_scale) */
    uint64_t chk_n, chk_eq, chk_dn, chk_up, chk_other, chk_w_eq, chk_w_n;
    uint64_t chk_ties, chk_up_tie, chk_eq_tie; /* exact fp32 products halfway between two bf16 */
    uint64_t visits;
    int moe_mirrors;       /* PN_IK_TT_MOE_MIRRORS: copies of the experts' A strips (1 off) */
    int mirror_check;      /* PN_IK_TT_MOE_MIRRORS_CHECK: every mirror read back against its primary, every visit */
    uint64_t mirror_checked, mirror_bad; /* strips compared, strips with a mirror unequal to the primary */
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
    float *aux_host, *aux_logical, *q_host; /* the plain attention's uploads, three pieces (ft_tt_op_ikattn.h) */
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
    double vis_proj_s, vis_attn_s, vis_wo_s, vis_down_s; /* attn_s by step: controllers / norms / projections (+ uploads),
                                                          * gate + ikattn_pre, W_o, its row down */
    /* pn_ik_tt_stream: the residual stream on the card (1: the MoE's output through the host's conv; 2: on the card) */
    int stream;
    pn_tt_ikres *ikr;
    const void *stream_seq;
    pn_tt_ikres_buffer taps_a[PN_IK_MAX_LAYERS], taps_f[PN_IK_MAX_LAYERS], q_attn[PN_IK_MAX_LAYERS],
        q_ffn[PN_IK_MAX_LAYERS], q_msg[PN_IK_MAX_LAYERS], g_ffn[PN_IK_MAX_LAYERS], q_out, g_out;
    pn_tt_ikres_buffer hist_a[PN_IK_MAX_SLOTS], hist_f[PN_IK_MAX_SLOTS];
    uint8_t ring_a[PN_IK_MAX_SLOTS], ring_f[PN_IK_MAX_SLOTS]; /* each ring's oldest row */
    pn_tt_activation in3s, msg4, msg_v[PN_IK_CTRL], head_x;
    /* PN_IK_TT_CTL=2 / 3 (build 19): a loop visit's FFN mix and its messages also to the pool (their pieces), the FFN
     * controller's gates and norm one ikres descriptor at two / three pieces; PN_IK_TT_CTL_NORMS=1 the controller's
     * two norms from the pieces too (a one-row ikres mix: the row's rms norm) */
    int ikctl, ikctl_norms;
    pn_tt_activation fg, fg_v[2]; /* forget, then gain: CTL's gates operand */
    /* PN_IK_TT_ACTL=1 (build 20; with CTL and its norms): a loop visit's attention mix also to the pool, each q / k / v
     * controller's norms one-row mixes of the pieces and its gates + the role's attention norm one CTL (gamma g_attn);
     * PN_IK_TT_ACTL_CHECK=1 checks every such CTL against its model (ft_iks_ctl) on the values read back.
     * ACTL=2: off the loop visits too, each role's attention norm fused into its mix (one query a descriptor: q_attn1
     * on a global layer) */
    int actl, actl_check, nrm_ready;
    pn_tt_ikres_buffer g_attn[PN_IK_MAX_LAYERS][3], q_attn1[PN_IK_MAX_LAYERS][3];
    uint64_t actl_n, actl_equal, actl_calls;
    int keep_out;                                             /* the MoE leaves its output on the card */
    int head_in_ready;                                        /* the head's input is on the card (head_in) */
    float *host_e;                                            /* [n_embd] */
    /* pn_ik_tt_replay: the shadow's card replays (the forward stays the CPU's) */
    pn_tt_activation rp_out;                                  /* the replayed mix's output */
    int replay_red; /* PN_IK_TT_REPLAY_RED=1: each mix in the other form; 2: cur's element 0 moved before each mix */
    uint64_t replay_mixes, replay_routes;
    double st_s[12];
    /* PN_IK_TT_CENSUS=1: after every stream step, each role's busy clock (control words 12-15) read and
     * its delta charged to the step: per role the busiest core's busy (cycles >> 4) and the descriptors finished. */
    int census;
    uint32_t cen_last[IK_CEN_CORES][3];                      /* every role's cores: busy, idle, count */
    uint64_t cen_busy[12][IK_CEN_ROLES], cen_desc[12][IK_CEN_ROLES]; /* [step][role] (ik_cen_role) */
    /* PN_IK_TT_BRIDGE=1: the attention mix is not awaited by the host; the visit's first norm waits for it on the
     * card (pn_tt_ikres_hand_off), and its completion proves the mix's. 2: also the visit chain (projections + the
     * fused gate -> ikattn_pre -> W_o) with no await between them: ikattn gated on the dense chain's member 0, W_o on
     * ikattn's member 0 (its join); W_o's own await proves the chain. */
    int bridge;
    int proj_defer; /* ik_tt_project leaves the projections chained (unflushed) */
    /* PN_IK_TT_TOKEN_BRIDGE=1: the MoE's down is not awaited; the post-MLP conv waits for it on the card (MoE member 0,
     * whose PULL covers every member) and its own await proves it. Never two ikres descriptors in flight (pn_tt_ikres.h):
     * the conv is awaited as before. */
    int tbridge;
    int moe_handed;               /* this visit's down is the post-MLP conv's gate */
    uint64_t tb_handed, tb_awaited; /* downs proven by the conv / awaited (no proof) */
    /* PN_TT_ISSUE_CENSUS=1: the host's transport time booked per stream step (the visit's three sub-steps as
     * IK_IC_PROJ..IK_IC_WO), beside the step's wall. */
    int icensus;
    /* PN_IK_TT_REPLAY=1: each token (the stream's visits through the head's top-N) goes through the on-card dispatch
     * recorder (pn_tt_dispatch.h): PN_TT_DISPATCH_SHADOW / _DRY / the live puller replay (PN_TT_DISPATCH, default 1).
     * 2: each token is one STREAMED segment set instead (pn_tt_dispatch_stream_begin_decode): the host's queue writes go
     * to the puller in chunks, its completion polls become the puller's AWAITs, a real read flushes. The stream runs
     * through the head's top-N on the card, or ends with the visits when the head is not there. */
    int replay_on;
    int streaming; /* this token's stream is open */
    uint64_t stream_tokens, stream_refused, stream_warm;
    /* After an idle gap the roles retire and re-arm on their next descriptor, which a stream cannot carry: the first
     * token after one runs host-issued (stream_warm), and the next forgets the stream's queues before it streams. */
    double stream_last; /* ik_now() at the last token's end; 0 before the first */
    int stream_resync;
    uint64_t forwards;
    /* PN_IK_TT_SLOT_RING=1: inside a streamed token each visit's routing slot is kept on the card (pn_tt_slot_ring.h:
     * an AWAIT on the router, then the puller's ROWCOPY) instead of read by the host (a drain each visit); the indices
     * come back in one read after the token, checked and traced in visit order. 2: each visit's slot is kept just
     * before the next visit's router is issued (and the last before the stream ends), when that router is long done,
     * so the puller's AWAIT on it does not hold back the visit's later issue. */
    int slot_ring_on;
    int ring_pending; /* mode 2: the visit (slot) kept at the next router issue, or -1 */
    pn_tt_slot_ring slot_ring;
    int moe_deferred;                        /* this visit's slot was kept, not read */
    int ring_order[PN_TT_SLOT_RING_MAX_VISITS]; /* the token's kept visits (slots), in visit order */
    int ring_n;
    uint64_t ring_tokens, ring_visits;
};

/* The dispatch puller's core for Inkling's streamed tokens: no role's (MoE 0-47, 64-70, 76-81, 113-119, 136-139; ikattn
 * 50-57, 120-135; eltwise 48, 49, 112; ikres 63; reduce 72, 88, 89; router 87; render 85, 86; head norm 91; dense
 * 96-111). */
#define IK_TT_PULLER_CORE_DEFAULT "92"

/* pn_ik_tt_report's stream families (ms a token). */
enum { IK_ST_EMBED, IK_ST_MSG, IK_ST_AMIX, IK_ST_VISIT, IK_ST_CONVA, IK_ST_FMIX, IK_ST_FCTL, IK_ST_MOE, IK_ST_CONVF,
       IK_ST_HEADMIX, IK_ST_N };
static const char *const ik_st_name[IK_ST_N] = {"embed up", "message mix", "attention mix", "visit (proj + attn + W_o)",
                                                "post-attention conv", "FFN mix (+ norm)", "FFN controller",
                                                "MoE", "post-MLP conv (+ add)", "head mix + norm"};

/* The issue census's visit sub-steps, after the stream families. */
enum { IK_IC_PROJ = IK_ST_N, IK_IC_ATTN, IK_IC_WO, IK_IC_N };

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

/* PN_IK_TT_MOE_MIRRORS_CHECK: every mirror of `a` read back and compared with its primary, byte for byte. */
static const char *ik_tt_mirror_check(pn_ik_tt *t, const pn_tt_activation *a) {
    const int equal = pn_tt_activation_mirrors_equal(t->device, a);

    if (equal < 0)
        return "mirror check read";
    t->mirror_checked++;
    t->mirror_bad += equal == 0;
    return NULL;
}

/* The token bridge: the next ikres descriptor (the post-MLP conv) gated on the MoE's down proof. 0 handed, -1 not (await
 * as before). */
static int ik_tt_hand_off_down(pn_ik_tt *t) {
    const pn_tt_residency *proof = pn_tt_moe_down_proof(t->device);

    return proof ? pn_tt_ikres_gate_next(t->ikr, proof) : -1;
}

/* PN_IK_TT_SLOT_RING 2: keep the pending visit's slot now (the router it waits on was issued before anything since).
 * 0, or -1 (the stream cannot: the token fails). */
static int ik_tt_ring_settle(pn_ik_tt *t) {
    const int v = t->ring_pending;

    t->ring_pending = -1;
    return t->slot_ring_on != 2 || v < 0 || pn_tt_slot_ring_save(t->device, &t->slot_ring, (uint32_t)v) == 1 ? 0 : -1;
}

static int ik_tt_moe(void *user, int il, int slot, const float *x, float *y, int *sel) {
    pn_ik_tt *t = user;
    const pn_ik_hparams *hp = &t->m->hp;
    const int k = hp->n_expert_used, F = hp->expert_ff, E = hp->n_embd;
    uint32_t index[64];
    float weight[64];
    double t0 = ik_now(), t1, t1a, t1b, t2, t3;
    const char *step;
    int bridged = 0;

    t->moe_deferred = 0;
    if (t->slot_ring_on == 2 && t->ring_pending >= 0 && ik_tt_ring_settle(t) != 0) {
        step = "slot ring";
        goto fail;
    }
    if ((step = "upload", t->normed_ready ? 0 : pn_tt_activation_upload(t->device, &t->normed, x, (uint32_t)E)) != 0 ||
        (t->mirror_check && t->normed.replica_count > 1u && (step = ik_tt_mirror_check(t, &t->normed)) != NULL) ||
        (step = "route", pn_tt_moe_route(t->device, &t->router[il], &t->normed)) != 0 ||
        (step = "gate/up", pn_tt_moe_gate_up_act(t->device, &t->gate_up[il], &t->normed, &t->act)) != 0)
        goto fail;
    if (t->moe_bridge && !t->scale_check && !t->mirror_check) {
        const uint32_t tiles = t->act.tile_count * (t->act.active_rows ? t->act.active_rows : 1u);

        bridged = pn_tt_moe_bridge_scale(t->device, tiles,
                                         t->card_scale == 2 ? FT_TT_OP_VECTOR_FN_MUL : FT_TT_OP_VECTOR_FN_MUL_RNE);
        if (bridged < 0) {
            step = "bridge";
            goto fail;
        }
        bridged = bridged == 0;
    }
    if (!bridged && (step = "gate/up await", pn_tt_moe_await(t->device)) != 0)
        goto fail;
    t->normed_ready = 0;
    t1 = ik_now();
    if (bridged) { /* the scale waits for gate/up on the card, down for the scale; the slot is read under them */
        t1a = t1b = t1;
        if ((step = "scale", (t->card_scale == 2 ? pn_tt_mul : pn_tt_mul_rne)(t->device, &t->act,
                                                                             pn_tt_moe_scale_strip(t->device),
                                                                             &t->scaled)) != 0 ||
            (step = "down", pn_tt_moe_down(t->device, &t->down[il], &t->scaled, &t->out)) != 0)
            goto fail;
        if (t->slot_ring_on && t->streaming && t->ring_n < (int)PN_TT_SLOT_RING_MAX_VISITS) {
            const int kept = t->slot_ring_on == 2 ? (t->ring_pending = slot, 1)
                                                  : pn_tt_slot_ring_save(t->device, &t->slot_ring, (uint32_t)slot);

            if (kept == 1) {
                t->ring_order[t->ring_n++] = slot;
                t->moe_deferred = 1;
                t2 = ik_now();
                goto down_await;
            }
            if (kept < 0 && t->ring_n > 0) { /* the token's earlier visits are kept: it cannot mix the two */
                step = "slot ring";
                goto fail;
            }
        }
        if ((step = "read slot", pn_tt_moe_read_slot(t->device, index, weight)) != 0)
            goto fail;
        for (int r = 0; r < k; r++) {
            if (index[r] >= (uint32_t)hp->n_expert) {
                step = "slot index";
                goto fail;
            }
            sel[r] = (int)index[r];
        }
        t2 = ik_now();
        goto down_await;
    }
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
    if ((t->mirror_check && t->scaled.replica_count > 1u && (step = ik_tt_mirror_check(t, &t->scaled)) != NULL) ||
        (step = "down", pn_tt_moe_down(t->device, &t->down[il], &t->scaled, &t->out)) != 0)
        goto fail;
down_await:
    if (t->tbridge >= 1 && t->keep_out && ik_tt_hand_off_down(t) == 0)
        t->moe_handed = 1; /* the post-MLP conv waits on the card; its completion settles the MoE */
    else if ((step = "down await", pn_tt_moe_await(t->device)) != 0)
        goto fail;
    t3 = ik_now();
    if ((step = "download out", t->keep_out ? 0 : pn_tt_activation_download(t->device, &t->out, y, (uint32_t)E)) != 0)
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

/* The token's kept routing slots (PN_IK_TT_SLOT_RING), after its stream ended: one read, each visit's indices checked
 * and traced in visit order, as the per-visit read did. `ok` 0 (the token failed) drops them. 0, or -1 (the read failed
 * or an index is out of range: the token is not trusted). */
static int ik_tt_ring_flush(pn_ik_tt *t, int ok) {
    const pn_ik_hparams *hp = &t->m->hp;
    const int k = hp->n_expert_used;
    uint32_t index[PN_TT_SLOT_RING_MAX_VISITS * 8];
    float ids[8];
    const int n = t->ring_n;

    t->ring_n = 0;
    t->ring_pending = -1;
    if (n == 0 || !ok)
        return 0;
    if (pn_tt_slot_ring_read(t->device, &t->slot_ring, t->slot_ring.visits, (uint32_t)k, index) != 0) {
        fprintf(stderr, "inkling2_tt: the slot ring read failed\n");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        const int v = t->ring_order[i];

        for (int r = 0; r < k; r++) {
            if (index[v * k + r] >= (uint32_t)hp->n_expert) {
                fprintf(stderr, "inkling2_tt: slot %d: kept expert index %u out of range\n", v, index[v * k + r]);
                return -1;
            }
            ids[r] = (float)index[v * k + r];
        }
        pn_ik_trace_emit("ffn_route", v, ids, k);
    }
    t->ring_tokens++;
    t->ring_visits += (uint64_t)n;
    return 0;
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

    if (n <= 0 || ask > PN_IK_HEAD_MAX_N || (t->streaming && ik_tt_ring_settle(t) != 0) ||
        (!t->head_in_ready && pn_tt_activation_upload(t->device, &t->head_in, x, (uint32_t)t->m->hp.n_embd) != 0) ||
        pn_tt_matvec_resident(t->device, &t->head_w, &t->head_in, &t->logits) != 0 ||
        pn_tt_topk(t->device, &t->logits, ask, idx, v, &got) != 0 || got != ask) {
        fprintf(stderr, "inkling2_tt: the head's top-%d failed on the card\n", n);
        if (t->streaming) { /* the token is not trusted; close its stream */
            t->streaming = 0;
            (void)pn_tt_dispatch_stream_end();
        }
        (void)ik_tt_ring_flush(t, 0);
        return -1;
    }
    t->head_in_ready = 0;
    if (t->replay_on == 1)
        pn_tt_dispatch_token_end(t->device, t->forwards);
    if (t->streaming) {
        const int settled = ik_tt_ring_settle(t);

        t->streaming = 0;
        if (!pn_tt_dispatch_stream_end() || settled != 0) {
            fprintf(stderr, "inkling2_tt: the token's stream failed on the card\n");
            (void)ik_tt_ring_flush(t, 0);
            return -1;
        }
        t->stream_tokens++;
    }
    if (ik_tt_ring_flush(t, 1) != 0)
        return -1;
    t->stream_last = ik_now();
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

#define IK_TT_POOL 128u /* stream vectors a token: the embedding, then two a visit (bump-allocated per token) */
#define IK_TT_AXV (IK_TT_POOL - 8u)  /* PN_IK_TT_ACTL: the loop visit's attention mix outputs (q, k, v; one if SWA) */
#define IK_TT_XV (IK_TT_POOL - 5u)   /* PN_IK_TT_CTL: the loop visit's FFN mix output (its pieces) */
#define IK_TT_MSGV (IK_TT_POOL - 4u) /* and its four messages; the bump allocation stops below IK_TT_AXV */

/* PN_IK_TT_ACTL_CHECK: the CTL just run (pool x / msg, the gates fg, gamma) against ft_iks_ctl on the values read
 * back; out the CTL's strip. Tallies actl_equal of actl_n. NULL, or the failed read. */
static const char *ik_tt_attn_ctl_check(pn_ik_tt *t, uint32_t xv, uint32_t mv, const float *gamma,
                                        const pn_tt_activation *out) {
    const int E = t->m->hp.n_embd;
    const ft_iks_config cfg = {{FT_IKS_EXACT, 24}, 0u, FT_IKS_KIND_F32, 1};
    float *x = calloc((size_t)(6 * E), sizeof(float));
    const char *step = NULL;

    if (!x)
        return "check buffers";
    if (pn_tt_ikres_get(t->ikr, xv, x) != 0 || pn_tt_ikres_get(t->ikr, mv, x + E) != 0 ||
        pn_tt_activation_download(t->device, &t->fg_v[0], x + 2 * E, (uint32_t)E) != 0 ||
        pn_tt_activation_download(t->device, &t->fg_v[1], x + 3 * E, (uint32_t)E) != 0 ||
        pn_tt_activation_download(t->device, out, x + 4 * E, (uint32_t)E) != 0) {
        step = "check reads";
    } else {
        ft_iks_ctl(&cfg, x, x + E, x + 2 * E, x + 3 * E, E, t->ikctl == 3 ? 3 : 2, gamma, t->m->hp.eps, 0, x + 5 * E);
        for (int i = 0; i < E; i++)
            t->actl_equal += memcmp(&x[4 * E + i], &x[5 * E + i], sizeof(float)) == 0;
        t->actl_n += (uint64_t)E;
    }
    free(x);
    return step;
}

/* PN_IK_TT_ACTL, a loop visit's role j from the stream: the controller's norms as one-row mixes of the pool's pieces
 * (the attention mix's output and the message), its three matvecs as ik_tt_control's (forget and gain into fg), then
 * one CTL with the role's attention norm into nrm[j]. NULL, or the failed step. */
static const char *ik_tt_attn_ctl(pn_ik_tt *t, int il, int j) {
    const pn_ik_layer *L = &t->m->layers[il];
    const int swa = t->m->hp.is_swa[il];
    const uint32_t xv = IK_TT_AXV + (uint32_t)(swa ? 0 : j), mv = IK_TT_MSGV + (uint32_t)j;
    const float *gamma = swa ? L->attn_norm : j == 0 ? L->q_norm : j == 1 ? L->k_norm : L->v_norm;

    if (pn_tt_ikres_mix(t->ikr, &xv, 1u, 1u, &t->q_ffn[il], NULL, &t->g0) != 0 ||
        pn_tt_ikres_mix(t->ikr, &mv, 1u, 1u, &t->q_ffn[il], NULL, &t->g1) != 0)
        return "attention control norms";
    if (pn_tt_matvec_resident(t->device, &t->w_down[il][j], &t->g, &t->d) != 0)
        return "attention control down";
    if (pn_tt_matvec_enqueue(t->device, &t->w_gain[il][j], &t->d, &t->fg_v[1]) != 0 ||
        pn_tt_matvec_enqueue(t->device, &t->w_forget[il][j], &t->d, &t->fg_v[0]) != 0 ||
        pn_tt_matvec_flush(t->device) != 0)
        return "attention control gain / forget";
    if (pn_tt_ikres_ctl(t->ikr, xv, mv, &t->fg, &t->g_attn[il][swa ? 0 : j], t->ikctl == 3, &t->nrm[j]) != 0)
        return "attention control gates (ikres)";
    t->actl_calls++;
    return t->actl_check ? ik_tt_attn_ctl_check(t, xv, mv, gamma, &t->nrm[j]) : NULL;
}

/* pn_ik_tt_projections: the visit's three mixed inputs (and messages) up; the controllers, the attention norms
 * (attn_norm on a sliding-window layer, q / k / v norms on a global one) and every projection on the card; only the
 * projections' rows come back. nrm[0] stays as the gate's input. */
/* The controllers, the attention norms and the projections of one visit into `dst` [7] (q, k, v, rel, sink,
 * k_dyn, v_dyn), all on the card, flushed. NULL, or the failed step. */
/* in3 NULL: the inputs are on the card already (the stream's mix: in_s[j], or in_s[0] for every role of a
 * sliding-window layer, whose mix has one query); msgs NULL with has_msgs: the messages too (msg_v). With
 * PN_IK_TT_ACTL a stream loop visit's role is ik_tt_attn_ctl (the pool's pieces, its norm inside). */
static const char *ik_tt_project(pn_ik_tt *t, int il, const float *in3, const float *msgs, int has_msgs,
                                 const pn_tt_activation *dst) {
    const pn_ik_hparams *hp = &t->m->hp;
    const int E = hp->n_embd, swa = hp->is_swa[il], roles = (swa && !has_msgs) ? 1 : 3;
    static const int input_of[7] = {0, 1, 2, 0, 0, 1, 2};
    const char *step = NULL;
    const int normed = !in3 && t->nrm_ready; /* ACTL 2 off the loop visits: the mixes wrote nrm[] */

    t->nrm_ready = 0;
    for (int j = 0; j < roles && !step && !normed; j++) {
        const pn_tt_activation *in = &t->in_s[in3 || !swa ? j : 0], *src = in;
        const pn_tt_activation *msg = msgs ? &t->msg_s : &t->msg_v[j];

        if (!in3 && has_msgs && t->actl && t->m->layers[il].attn_query) {
            step = ik_tt_attn_ctl(t, il, j);
            continue;
        }
        if (in3 && pn_tt_activation_upload(t->device, &t->in_s[j], in3 + (size_t)j * (size_t)E, (uint32_t)E) != 0)
            step = "input up";
        else if (has_msgs) {
            if (msgs && pn_tt_activation_upload(t->device, &t->msg_s, msgs + (size_t)j * (size_t)E, (uint32_t)E) != 0)
                step = "message up";
            else if ((step = ik_tt_control(t, il, j, in, msg, &t->ctl)) == NULL)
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
    if (!step && !t->proj_defer && pn_tt_matvec_flush(t->device) != 0)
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
    const char *step = ik_tt_project(t, il, in3, msgs, msgs != NULL, t->o_s);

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

/* PN_IK_TT_CTL, a loop visit's FFN side from the stream: the controller's norms (the strips', or the pieces' by a
 * one-row ikres mix) and its three matvecs as ik_tt_control's, forget and gain into fg, then one ikres CTL: the
 * gates at the pool's pieces and the FFN norm into the MoE's input strip. NULL, or the failed step. */
static const char *ik_tt_ffn_ctl(pn_ik_tt *t, int il) {
    const uint32_t xv = IK_TT_XV, mv = IK_TT_MSGV + 3u;

    if (t->ikctl_norms ? pn_tt_ikres_mix(t->ikr, &xv, 1u, 1u, &t->q_ffn[il], NULL, &t->g0) != 0 ||
                           pn_tt_ikres_mix(t->ikr, &mv, 1u, 1u, &t->q_ffn[il], NULL, &t->g1) != 0
                     : pn_tt_rms_norm(t->device, &t->n_unit, &t->in_s[0], &t->g0) != 0 ||
                           pn_tt_rms_norm(t->device, &t->n_unit, &t->msg_v[3], &t->g1) != 0)
        return "control norms";
    if (pn_tt_matvec_resident(t->device, &t->w_down[il][3], &t->g, &t->d) != 0)
        return "control down";
    if (pn_tt_matvec_enqueue(t->device, &t->w_gain[il][3], &t->d, &t->fg_v[1]) != 0 ||
        pn_tt_matvec_enqueue(t->device, &t->w_forget[il][3], &t->d, &t->fg_v[0]) != 0 ||
        pn_tt_matvec_flush(t->device) != 0)
        return "control gain / forget";
    if (pn_tt_ikres_ctl(t->ikr, xv, mv, &t->fg, &t->g_ffn[il], t->ikctl == 3, &t->normed) != 0)
        return "control gates (ikres)";
    return NULL;
}

/* pn_ik_tt_projections, a loop visit's FFN side: the controller and the FFN norm, into the MoE's input strip. */
/* x NULL: the input (in_s[0]) and the message (msg_v[3]) are on the card already (the stream). */
static int ik_tt_ffn(void *user, int il, const float *x, const float *msg) {
    pn_ik_tt *t = user;
    const int E = t->m->hp.n_embd;
    const double t0 = ik_now();
    const pn_tt_activation *m = x ? &t->msg_s : &t->msg_v[3];
    const char *step = NULL;

    if (x && (pn_tt_activation_upload(t->device, &t->in_s[0], x, (uint32_t)E) != 0 ||
              pn_tt_activation_upload(t->device, &t->msg_s, msg, (uint32_t)E) != 0))
        step = "up";
    else if (!x && t->ikctl)
        step = ik_tt_ffn_ctl(t, il);
    else if ((step = ik_tt_control(t, il, 3, &t->in_s[0], m, &t->ctl)) == NULL &&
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
/* The visit's attention side on the card up to W_o's row in wo_out (ik_tt_project's in3 / msgs / has_msgs). NULL, or
 * the failed step. */
/* PN_TT_ISSUE_CENSUS: the transport accesses since the last fold are step k's. */
static void ik_ic_fold(pn_ik_tt *t, int k) {
    if (t->icensus > 0)
        pn_tt_issue_census_fold((unsigned)k);
}

static const char *ik_tt_visit_card(pn_ik_tt *t, const void *seq, int il, int slot, int pos, const float *in3,
                                    const float *msgs, int has_msgs, float tau) {
    double t0 = ik_now(), t1;
    const char *step;

    if (seq != t->attn_seq) {
        if (pos != 0)
            return "a second sequence past position 0 (the card holds one sequence's caches)";
        t->attn_seq = seq;
    }
    if (t->bridge >= 2 && t->gate_fuse && !in3 && !msgs) {
        const ft_tt_queue *proof;

        t->proj_defer = 1;
        step = ik_tt_project(t, il, NULL, NULL, has_msgs, t->raw_view);
        t->proj_defer = 0;
        if (!step && pn_tt_matvec_enqueue(t->device, &t->w_gate[il], &t->nrm[0], &t->gate) != 0)
            step = "gate";
        if (step)
            return step;
        t1 = ik_now();
        t->vis_proj_s += t1 - t0;
        ik_ic_fold(t, IK_IC_PROJ);
        /* the chain's proof: member 0's count, when its last descriptor carries the M2 pull; else flush as before */
        if ((proof = pn_tt_group_chain_proof(t->device)) != NULL) {
            if (pn_tt_ikattn_run_pre_gated(t->attn, (uint32_t)slot, (uint32_t)il, (uint32_t)pos, &t->raw,
                                           &t->raw_layout, !t->m->hp.is_swa[il], tau, &t->gate, &t->att_out,
                                           proof) != 0)
                return "attention";
            t0 = ik_now();
            t->vis_attn_s += t0 - t1;
            ik_ic_fold(t, IK_IC_ATTN);
            /* W_o's members wait on the card for ikattn's join; W_o's await then proves ikattn */
            if (pn_tt_group_gate_next(t->device, pn_tt_ikattn_proof(t->attn)) != 0 ||
                pn_tt_matvec_resident(t->device, &t->w_o[il], &t->att_out, &t->wo_out) != 0) {
                (void)pn_tt_ikattn_settle(t->attn, 0);
                return "output projection";
            }
            if (pn_tt_ikattn_settle(t->attn, 1) != 0)
                return "attention";
            t->vis_wo_s += ik_now() - t0;
            ik_ic_fold(t, IK_IC_WO);
            return NULL;
        }
        if (pn_tt_matvec_flush(t->device) != 0)
            return "projections";
        t0 = ik_now();
        if (pn_tt_ikattn_run_pre(t->attn, (uint32_t)slot, (uint32_t)il, (uint32_t)pos, &t->raw, &t->raw_layout,
                                 !t->m->hp.is_swa[il], tau, &t->gate, &t->att_out) != 0)
            return "attention";
        t1 = ik_now();
        t->vis_attn_s += t1 - t0;
        ik_ic_fold(t, IK_IC_ATTN);
        if (pn_tt_matvec_resident(t->device, &t->w_o[il], &t->att_out, &t->wo_out) != 0)
            return "output projection";
        t->vis_wo_s += ik_now() - t1;
        ik_ic_fold(t, IK_IC_WO);
        return NULL;
    }
    if ((step = ik_tt_project(t, il, in3, msgs, has_msgs, t->raw_view)) != NULL)
        return step;
    t1 = ik_now();
    t->vis_proj_s += t1 - t0;
    ik_ic_fold(t, IK_IC_PROJ);
    if (t->gate_fuse && pn_tt_matvec_resident(t->device, &t->w_gate[il], &t->nrm[0], &t->gate) != 0)
        return "gate";
    if (pn_tt_ikattn_run_pre(t->attn, (uint32_t)slot, (uint32_t)il, (uint32_t)pos, &t->raw, &t->raw_layout,
                             !t->m->hp.is_swa[il], tau, t->gate_fuse ? &t->gate : NULL, &t->att_out) != 0)
        return "attention";
    if (!t->gate_fuse && pn_tt_matvec_resident(t->device, &t->w_gate[il], &t->nrm[0], &t->gate) != 0)
        return "gate";
    if (!t->gate_fuse && pn_tt_sigmoid_mul(t->device, &t->gate, &t->att_out, &t->scratch, &t->gated) != 0)
        return "sigmoid gate";
    t0 = ik_now();
    t->vis_attn_s += t0 - t1;
    ik_ic_fold(t, IK_IC_ATTN);
    if (pn_tt_matvec_resident(t->device, &t->w_o[il], t->gate_fuse ? &t->att_out : &t->gated, &t->wo_out) != 0)
        return "output projection";
    t->vis_wo_s += ik_now() - t0;
    ik_ic_fold(t, IK_IC_WO);
    return NULL;
}

static int ik_tt_visit(void *user, const void *seq, int il, int slot, int pos, const float *in3, const float *msgs,
                       float tau, float *wo) {
    pn_ik_tt *t = user;
    const int E = t->m->hp.n_embd;
    const double t0 = ik_now();
    const char *step = ik_tt_visit_card(t, seq, il, slot, pos, in3, msgs, msgs != NULL, tau);
    double t1 = ik_now();

    if (!step && pn_tt_activation_download(t->device, &t->wo_out, wo, (uint32_t)E) != 0)
        step = "out down";
    if (step) {
        fprintf(stderr, "inkling2_tt: layer %d slot %d position %d: visit step '%s' failed\n", il, slot, pos, step);
        return -1;
    }
    t->vis_down_s += ik_now() - t1;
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
    rc |= pn_tt_activation_alloc(t->device, 3u * ET, &t->in3s); /* one strip: the stream's mix writes all three */
    for (int j = 0; j < 3 && rc == 0; j++) {
        t->in_s[j] = ik_tt_view(&t->in3s, (uint32_t)j * ET, ET);
        rc |= pn_tt_activation_alloc(t->device, ET, &t->nrm[j]);
    }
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

/* ===== pn_ik_tt_stream: the residual stream on the card ================================================== */


typedef struct {
    uint32_t v[16];
    uint32_t n;
} ik_tt_rows;

/* The census read: every role's cores, the deltas since the last read charged to step k (k < 0: the baseline). The
 * head's top-N (the sample residency) keeps no busy clock and is not read. */
static void ik_tt_census(pn_ik_tt *t, int k) {
    uint32_t w[IK_CEN_CORES][4], n[IK_CEN_ROLES], base[IK_CEN_ROLES];
    int have_router = 0;

    base[0] = 0u;
    for (int role = 1; role < IK_CEN_ROLES; role++)
        base[role] = base[role - 1] + ik_cen_cap[role - 1];
    n[IK_CEN_IKRES] = pn_tt_ikres_busy(t->ikr, w[base[IK_CEN_IKRES]]) == 0 ? 1u : 0u;
    n[IK_CEN_IKATTN] = pn_tt_ikattn_busy(t->attn, w + base[IK_CEN_IKATTN], ik_cen_cap[IK_CEN_IKATTN]);
    n[IK_CEN_DENSE] = pn_tt_device_group_busy(t->device, w + base[IK_CEN_DENSE], ik_cen_cap[IK_CEN_DENSE]);
    n[IK_CEN_REDUCE] = pn_tt_device_reduce_busy(t->device, w + base[IK_CEN_REDUCE], ik_cen_cap[IK_CEN_REDUCE]);
    n[IK_CEN_ELTWISE] = pn_tt_device_eltwise_busy(t->device, w + base[IK_CEN_ELTWISE], ik_cen_cap[IK_CEN_ELTWISE]);
    n[IK_CEN_MOE] = pn_tt_moe_busy(t->device, w + base[IK_CEN_MOE], ik_cen_cap[IK_CEN_MOE], w[base[IK_CEN_ROUTER]],
                                   &have_router);
    n[IK_CEN_ROUTER] = have_router ? 1u : 0u;
    for (int role = 0; role < IK_CEN_ROLES; role++) {
        uint32_t busy_max = 0u, desc = 0u;

        for (uint32_t c = 0; c < n[role]; c++) {
            uint32_t *last = t->cen_last[base[role] + c], d[3];

            for (int j = 0; j < 3; j++) { /* a re-arm restarts a counter: its whole new count is this window's */
                d[j] = w[base[role] + c][j + 1] >= last[j] ? w[base[role] + c][j + 1] - last[j] : w[base[role] + c][j + 1];
                last[j] = w[base[role] + c][j + 1];
            }
            busy_max = d[0] > busy_max ? d[0] : busy_max;
            desc += d[2];
        }
        if (k >= 0)
            t->cen_busy[k][role] += busy_max, t->cen_desc[k][role] += desc;
    }
}

static void ik_st_add(pn_ik_tt *t, int k, double t0) {
    t->st_s[k] += ik_now() - t0;
    ik_ic_fold(t, k);
    if (t->census)
        ik_tt_census(t, k);
}

/* The mix of `rows` + `last` under `q` (nq queries) into `out`, normed with `g` when non-NULL. NULL, or the step. */
static const char *ik_tt_mix(pn_ik_tt *t, const ik_tt_rows *rows, uint32_t last, const pn_tt_ikres_buffer *q, uint32_t nq,
                             const pn_tt_ikres_buffer *g, const pn_tt_activation *out) {
    uint32_t r[16], n = 0;

    for (uint32_t i = 0; i < rows->n; i++) /* the oracle's order: newest first, then cur */
        r[n++] = rows->v[rows->n - 1u - i];
    r[n++] = last;
    return pn_tt_ikres_mix(t->ikr, r, n, nq, q, g, out) != 0 ? "mix" : NULL;
}

/* ik_tt_mix without a norm, its nq outputs also pool vectors pool_out.. (PN_IK_TT_CTL). NULL, or the step. */
static const char *ik_tt_mix_pool(pn_ik_tt *t, const ik_tt_rows *rows, uint32_t last, const pn_tt_ikres_buffer *q,
                                  uint32_t nq, const pn_tt_activation *out, uint32_t pool_out) {
    uint32_t r[16], n = 0;

    for (uint32_t i = 0; i < rows->n; i++)
        r[n++] = rows->v[rows->n - 1u - i];
    r[n++] = last;
    return pn_tt_ikres_mix_pool(t->ikr, r, n, nq, q, out, pool_out) != 0 ? "mix to the pool" : NULL;
}

/* One conv ring step: order oldest first, then the ring's oldest row moves on. */
static void ik_tt_ring(uint8_t *head, uint32_t order[3]) {
    for (uint32_t k = 0; k < 3u; k++)
        order[k] = (*head + k) % 3u;
    *head = (uint8_t)((*head + 1u) % 3u);
}

/* One visit on the card. cur / blocks are the token's; `*next` the pool's next free vector. NULL, or the step. */
static const char *ik_tt_stream_visit(pn_ik_tt *t, pn_ik_state *st, int il, int slot, int ip, int has_msgs, float tau,
                                      const float *x0, uint32_t *cur, ik_tt_rows *blocks, uint32_t *next) {
    const pn_ik_hparams *hp = &t->m->hp;
    const pn_ik_layer *L = &t->m->layers[il];
    const int E = hp->n_embd, swa = hp->is_swa[il];
    const uint32_t a = (*next)++, c2 = (*next)++;
    uint32_t order[3];
    int sel[64];
    float ids[64];
    double t0 = ik_now();
    const char *step = NULL;

    if (c2 >= IK_TT_AXV)
        return "pool";
    if (L->attn_query) {
        if (t->bridge)
            pn_tt_ikres_defer_next(t->ikr);
        if (has_msgs && t->actl)
            step = ik_tt_mix_pool(t, blocks, *cur, &t->q_attn[il], swa ? 1u : 3u, &t->in3s, IK_TT_AXV);
        else if (t->actl >= 2) /* each role's norm fused into its own one-query mix, into nrm[j] */
            for (int j = 0; j < (swa ? 1 : 3) && !step; j++)
                step = ik_tt_mix(t, blocks, *cur, swa ? &t->q_attn[il] : &t->q_attn1[il][j], 1u, &t->g_attn[il][j],
                                 &t->nrm[j]);
        else
            step = ik_tt_mix(t, blocks, *cur, &t->q_attn[il], swa ? 1u : 3u, NULL, &t->in3s);
        t->nrm_ready = !step && !has_msgs && t->actl >= 2;
        if (!step && t->bridge && pn_tt_ikres_hand_off(t->ikr) != 0)
            step = "mix hand-off";
    } else { /* no depth mix (layer 0): every role's input is cur itself */
        const float *x = x0;

        if (!x && pn_tt_ikres_get(t->ikr, *cur, t->host_e) == 0)
            x = t->host_e;
        for (int j = 0; j < 3 && x && !step; j++)
            if (pn_tt_activation_upload(t->device, &t->in_s[j], x, (uint32_t)E) != 0)
                step = "input up";
        if (!x)
            step = "cur down";
    }
    ik_st_add(t, IK_ST_AMIX, t0);
    t0 = ik_now();
    if (!step)
        step = ik_tt_visit_card(t, st, il, slot, st->n_pos, NULL, NULL, has_msgs, tau);
    /* the first norm (inside the visit) consumed the mix's gate: its completion proves the mix's */
    if (t->bridge && pn_tt_ikres_hand_off_done(t->ikr, step == NULL) != 0 && !step)
        step = "mix hand-off";
    ik_st_add(t, IK_ST_VISIT, t0);
    t0 = ik_now();
    if (step)
        return step;
    ik_tt_ring(&t->ring_a[slot], order);
    if (ip % hp->block == 0)
        blocks->v[blocks->n++] = *cur;
    if (pn_tt_ikres_conv(t->ikr, *cur, a, ip % hp->block != 0, &t->wo_out, &t->taps_a[il], &t->hist_a[slot], order) != 0)
        return "post-attention conv";
    ik_st_add(t, IK_ST_CONVA, t0);
    t0 = ik_now();
    if (has_msgs && t->ikctl)
        step = ik_tt_mix_pool(t, blocks, a, &t->q_ffn[il], 1u, &t->in_s[0], IK_TT_XV);
    else
        step = ik_tt_mix(t, blocks, a, &t->q_ffn[il], 1u, has_msgs ? NULL : &t->g_ffn[il],
                         has_msgs ? &t->in_s[0] : &t->normed);
    if (step)
        return step;
    ik_st_add(t, IK_ST_FMIX, t0);
    t0 = ik_now();
    if (has_msgs) {
        if (ik_tt_ffn(t, il, NULL, NULL) != 0)
            return "FFN controller";
    } else {
        t->normed_ready = 1;
    }
    ik_st_add(t, IK_ST_FCTL, t0);
    t0 = ik_now();
    t->keep_out = t->stream == 2;
    if (ik_tt_moe(t, il, slot, NULL, t->host_e, sel) != 0) {
        if (t->moe_handed) { /* handed, then a later step failed: nothing is proven */
            t->moe_handed = 0;
            (void)pn_tt_ikres_gate_done(t->ikr, 0);
            (void)pn_tt_moe_settle_proven(t->device, false);
        }
        return "MoE";
    }
    t->keep_out = 0;
    if (!t->moe_deferred) { /* a kept slot is checked and traced after the token (ik_tt_ring_flush) */
        for (int k = 0; k < hp->n_expert_used; k++)
            ids[k] = (float)sel[k];
        pn_ik_trace_emit("ffn_route", slot, ids, hp->n_expert_used);
    }
    ik_st_add(t, IK_ST_MOE, t0);
    t0 = ik_now();
    if (t->stream == 2) {
        ik_tt_ring(&t->ring_f[slot], order);
        const int rc = pn_tt_ikres_conv(t->ikr, a, c2, 1, &t->out, &t->taps_f[il], &t->hist_f[slot], order);

        if (t->moe_handed) { /* the conv waited for down on the card: its completion proves it, else await it */
            const int proven = pn_tt_ikres_gate_done(t->ikr, rc == 0);

            t->moe_handed = 0;
            *(proven ? &t->tb_handed : &t->tb_awaited) += 1u;
            if (pn_tt_moe_settle_proven(t->device, proven) != 0)
                return "MoE";
        }
        if (rc != 0)
            return "post-MLP conv";
    } else { /* the MoE's output came down: the host's conv, its sum added on the card */
        float *yc = t->host_e + E;

        pn_ik_conv(t->host_e, L->ffn_conv, st->slots[slot].hf, hp->conv, E, NULL, 0, yc);
        if (pn_tt_ikres_add(t->ikr, a, c2, yc) != 0)
            return "post-MLP add";
    }
    ik_st_add(t, IK_ST_CONVF, t0);
    *cur = c2;
    return NULL;
}

static int ik_tt_token(void *user, pn_ik_state_t *st, const float *x, float tau, float *out) {
    pn_ik_tt *t = user;
    const pn_ik_hparams *hp = &t->m->hp;
    const int start = hp->core_start, end = hp->core_end;
    ik_tt_rows blocks = {{0}, 0}, prelude_blocks, bank;
    uint32_t next = 0, cur, prelude, bank_out = 0;
    double t0 = ik_now();
    const char *step = NULL;

    if (st != t->stream_seq || st->n_pos == 0) { /* a new sequence: its rings start empty */
        if (st->n_pos != 0) {
            fprintf(stderr, "inkling2_tt: a second sequence at position %d: the card holds one sequence\\n", st->n_pos);
            return -1;
        }
        for (int sl = 0; sl < hp->n_slot; sl++)
            if (pn_tt_ikres_zero_history(t->ikr, &t->hist_a[sl]) != 0 ||
                (t->stream == 2 && pn_tt_ikres_zero_history(t->ikr, &t->hist_f[sl]) != 0))
                return -1;
        memset(t->ring_a, 0, sizeof(t->ring_a));
        memset(t->ring_f, 0, sizeof(t->ring_f));
        t->stream_seq = st;
        if (t->replay_on)
            pn_tt_dispatch_sequence_reset();
    }
    if (t->icensus == 0 && pn_tt_issue_census_enabled()) { /* every role is armed by the first token */
        t->icensus = pn_tt_issue_census_arm(t->device) == 0 ? 1 : -1;
        fprintf(stderr, "inkling2_tt: issue census %s\n", t->icensus > 0 ? "armed" : "did not arm");
    }
    if (t->replay_on == 1)
        pn_tt_dispatch_token_begin(t->device, ++t->forwards);
    if (t->replay_on == 2) {
        const long limit_ms = pn_tt_residency_idle_retire_limit_ms();

        if (t->stream_last == 0.0 || (limit_ms > 0 && (t0 - t->stream_last) * 2e3 >= (double)limit_ms)) {
            t->stream_warm++; /* host-issued: every role re-arms here if it must */
            t->stream_resync = 1;
        } else {
            if (t->stream_resync)
                pn_tt_dispatch_stream_forget_queues();
            t->stream_resync = 0;
            t->streaming = pn_tt_dispatch_stream_begin_decode(t->device);
            t->stream_refused += !t->streaming;
        }
    }
    cur = next++;
    if (pn_tt_ikres_put(t->ikr, cur, x) != 0)
        return -1;
    ik_st_add(t, IK_ST_EMBED, t0);
    for (int il = 0; il < start && !step; il++)
        step = ik_tt_stream_visit(t, st, il, il, il, 0, tau, il == 0 ? x : NULL, &cur, &blocks, &next);
    prelude = cur;
    prelude_blocks = blocks;
    for (int pass = 0; pass < hp->passes && !step; pass++) {
        if (pass > 0) {
            bank.n = 0;
            for (uint32_t i = prelude_blocks.n + 1u; i < blocks.n; i++)
                bank.v[bank.n++] = blocks.v[i];
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end && !step; ip++) {
            const int slot = pass == 0 ? ip : hp->n_layer + (pass - 1) * (end - start) + (ip - start);

            if (pass > 0) {
                t0 = ik_now();
                step = t->ikctl ? ik_tt_mix_pool(t, &bank, bank_out, &t->q_msg[ip], PN_IK_CTRL, &t->msg4, IK_TT_MSGV)
                              : ik_tt_mix(t, &bank, bank_out, &t->q_msg[ip], PN_IK_CTRL, NULL, &t->msg4);
                ik_st_add(t, IK_ST_MSG, t0);
            }
            if (!step)
                step = ik_tt_stream_visit(t, st, ip, slot, ip, pass > 0, tau, NULL, &cur, &blocks, &next);
        }
    }
    for (int il = end; il < hp->n_layer && !step; il++)
        step = ik_tt_stream_visit(t, st, il, il, il, 0, tau, NULL, &cur, &blocks, &next);
    t0 = ik_now();
    if (!step)
        step = ik_tt_mix(t, &blocks, cur, &t->q_out, 1u, &t->g_out, t->head ? &t->head_in : &t->head_x);
    if (!step && (!t->head || t->m->head_topn <= 0) &&
        pn_tt_activation_download(t->device, t->head ? &t->head_in : &t->head_x, out, (uint32_t)hp->n_embd) != 0)
        step = "head input down";
    ik_st_add(t, IK_ST_HEADMIX, t0);
    if (step) {
        fprintf(stderr, "inkling2_tt: position %d: stream step '%s' failed\\n", st->n_pos, step);
        if (t->streaming) { /* nothing of the token is trusted; close the stream */
            t->streaming = 0;
            (void)pn_tt_dispatch_stream_end();
        }
        (void)ik_tt_ring_flush(t, 0);
        return -1;
    }
    t->head_in_ready = t->head && t->m->head_topn > 0;
    if (!t->head_in_ready)
        t->stream_last = ik_now();
    if (t->streaming && !t->head_in_ready) { /* no top-N on the card follows: the token's stream ends here */
        const int settled = ik_tt_ring_settle(t);

        t->streaming = 0;
        if (!pn_tt_dispatch_stream_end() || settled != 0) {
            fprintf(stderr, "inkling2_tt: the token's stream failed on the card\n");
            (void)ik_tt_ring_flush(t, 0);
            return -1;
        }
        t->stream_tokens++;
        if (ik_tt_ring_flush(t, 1) != 0)
            return -1;
    }
    return 0;
}

/* The token embedding stays in the host's mapping of the GGUF: on a disk-backed mapping each new token's row is a
 * seek (~20 ms a token on a laptop disk). Once the stream is armed (the uploads before it stream every weight through
 * the page cache), the table is read in, in order: the advice, then one read a page (the advice alone is
 * asynchronous and races the first tokens). The same bytes: nothing but the speed changes. PN_IK_EMBED_PREFETCH=0 skips
 * it. */
static void ik_tt_prefetch_embed(const pn_ik_model *m) {
    const char *env = getenv("PN_IK_EMBED_PREFETCH");
    const long page = sysconf(_SC_PAGESIZE);
    const double t0 = ik_now();
    uintptr_t lo, hi;

    if ((env && strcmp(env, "0") == 0) || page <= 0 || !m->embed.data)
        return;
    lo = (uintptr_t)m->embed.data & ~(uintptr_t)(page - 1);
    hi = (uintptr_t)m->embed.data + (size_t)m->hp.vocab_padded * m->embed.row_stride;
    if (madvise((void *)lo, (size_t)(hi - lo), MADV_WILLNEED) != 0)
        fprintf(stderr, "inkling2_tt: the embedding advice was refused (%s)\n", strerror(errno));
    for (uintptr_t p = (uintptr_t)m->embed.data; p < hi; p = (p | (uintptr_t)(page - 1)) + 1u)
        (void)*(const volatile unsigned char *)p;
    fprintf(stderr, "inkling2_tt: the embedding read in (%.1f MB, %.2f s)\n", (double)(hi - lo) / 1048576.0,
            ik_now() - t0);
}

/* The shadow's FFN mix replay: rows (oldest block first, then cur) into pool vectors 0.., the mix in the card's order
 * (newest block first, then cur) into rp_out, its bf16 values down. */
static int ik_tt_replay_mix(void *user, int il, const float *const *rows, int nr, int norm, int mix32, float *out) {
    pn_ik_tt *t = user;
    const int E = t->m->hp.n_embd;
    uint32_t r[16], n = 0;

    if (nr < 1 || nr > 16)
        return -1;
    for (int i = 0; i < nr; i++) {
        float *moved = NULL;
        int rc;

        if (t->replay_red == 2 && i == nr - 1) { /* RED 2: cur's element 0 moved */
            if (!(moved = malloc((size_t)E * sizeof(float))))
                return -1;
            memcpy(moved, rows[i], (size_t)E * sizeof(float));
            moved[0] = 2.0f * moved[0] + 1.0f;
        }
        rc = pn_tt_ikres_put(t->ikr, (uint32_t)i, moved ? moved : rows[i]);
        free(moved);
        if (rc != 0)
            return -1;
    }
    for (int i = nr - 2; i >= 0; i--)
        r[n++] = (uint32_t)i;
    r[n++] = (uint32_t)(nr - 1);
    pn_tt_ikres_set_mix32(t->ikr, t->replay_red == 1 ? !mix32 : mix32);
    if (pn_tt_ikres_mix(t->ikr, r, n, 1u, &t->q_ffn[il], norm ? &t->g_ffn[il] : NULL, &t->rp_out) != 0 ||
        pn_tt_activation_download(t->device, &t->rp_out, out, (uint32_t)E) != 0) {
        fprintf(stderr, "inkling2_tt: layer %d: the mix replay failed\n", il);
        return -1;
    }
    t->replay_mixes++;
    return 0;
}

/* The shadow's router replay: x up as the MoE's input, the forward's route + gate/up + await, the slot's ids. */
static int ik_tt_replay_route(void *user, int il, const float *x, int *ids) {
    pn_ik_tt *t = user;
    const pn_ik_hparams *hp = &t->m->hp;
    uint32_t index[64];
    float weight[64];

    if (pn_tt_activation_upload(t->device, &t->normed, x, (uint32_t)hp->n_embd) != 0 ||
        pn_tt_moe_route(t->device, &t->router[il], &t->normed) != 0 ||
        pn_tt_moe_gate_up_act(t->device, &t->gate_up[il], &t->normed, &t->act) != 0 || pn_tt_moe_await(t->device) != 0 ||
        pn_tt_moe_read_slot(t->device, index, weight) != 0) {
        fprintf(stderr, "inkling2_tt: layer %d: the route replay failed\n", il);
        return -1;
    }
    for (int k = 0; k < hp->n_expert_used; k++)
        ids[k] = (int)index[k];
    t->replay_routes++;
    return 0;
}

int pn_ik_tt_replay(pn_ik_tt *t) {
    const pn_ik_model *m = t ? t->m : NULL;
    const pn_ik_hparams *hp = m ? &m->hp : NULL;
    const uint32_t ET = hp ? (uint32_t)(hp->n_embd / IK_TT_TILE) : 0u;
    const char *red = getenv("PN_IK_TT_REPLAY_RED");
    int rc = 0;

    if (!t || t->ikr || hp->n_embd % IK_TT_TILE) {
        fprintf(stderr, "inkling2_tt: the replays need the card open with nothing else armed\n");
        return -1;
    }
    t->ikr = pn_tt_ikres_arm(t->device, ET, IK_TT_POOL, hp->eps, 1.0f / sqrtf((float)(hp->conv + 1)));
    if (!t->ikr)
        return -1;
    for (int il = 0; il < hp->n_layer && rc == 0; il++)
        rc |= pn_tt_ikres_queries(t->ikr, m->layers[il].ffn_query, 1u, &t->q_ffn[il]) |
              pn_tt_ikres_gamma(t->ikr, m->layers[il].ffn_norm, &t->g_ffn[il]);
    if (rc != 0 || pn_tt_activation_alloc(t->device, ET, &t->rp_out) != 0) {
        fprintf(stderr, "inkling2_tt: the replays' constants did not place\n");
        return -1;
    }
    t->replay_red = red ? atoi(red) : 0;
    t->m->moe_fn = NULL; /* the forward stays the CPU's */
    t->m->moe_user = NULL;
    t->m->replay_mix = ik_tt_replay_mix;
    t->m->replay_route = ik_tt_replay_route;
    t->m->replay_user = t;
    fprintf(stderr, "inkling2_tt: the shadow's card replays armed (FFN mix, router)%s\n",
            t->replay_red == 1   ? "; RED PN_IK_TT_REPLAY_RED: each mix in the other form"
            : t->replay_red == 2 ? "; RED PN_IK_TT_REPLAY_RED: cur's element 0 moved before each mix"
                                 : "");
    return 0;
}

int pn_ik_tt_stream(pn_ik_tt *t, int mode) {
    const pn_ik_model *m = t ? t->m : NULL;
    const pn_ik_hparams *hp = m ? &m->hp : NULL;
    const uint32_t ET = hp ? (uint32_t)(hp->n_embd / IK_TT_TILE) : 0u;
    int rc = 0;

    if (!t || (mode != 1 && mode != 2) || !t->attn_pre || !t->proj || hp->conv != 4 || hp->n_embd % IK_TT_TILE ||
        hp->block <= 0) {
        fprintf(stderr, "inkling2_tt: the stream on the card needs the whole visit there (PN_IK_TT_PRE / _PROJ) and a "
                        "4-tap conv\\n");
        return -1;
    }
    t->ikr = pn_tt_ikres_arm(t->device, ET, IK_TT_POOL, hp->eps, 1.0f / sqrtf((float)(hp->conv + 1)));
    t->host_e = calloc((size_t)2u * (size_t)hp->n_embd, sizeof(float));
    if (!t->ikr || !t->host_e)
        return -1;
    /* ikres writes the MoE's input: its writes fan out to the mirrors (an empty table without them) */
    if (pn_tt_publish_replica_map_to(t->device, pn_tt_ikres_residency(t->ikr), "the ikres residency") != 0)
        return -1;
    for (int il = 0; il < hp->n_layer && rc == 0; il++) {
        const pn_ik_layer *L = &m->layers[il];

        rc |= pn_tt_ikres_taps(t->ikr, L->post_conv, &t->taps_a[il]) | pn_tt_ikres_taps(t->ikr, L->ffn_conv, &t->taps_f[il]);
        if (L->attn_query)
            rc |= pn_tt_ikres_queries(t->ikr, L->attn_query, hp->is_swa[il] ? 1u : 3u, &t->q_attn[il]);
        rc |= pn_tt_ikres_queries(t->ikr, L->ffn_query, 1u, &t->q_ffn[il]) | pn_tt_ikres_gamma(t->ikr, L->ffn_norm, &t->g_ffn[il]);
        if (il >= hp->core_start && il < hp->core_end)
            rc |= pn_tt_ikres_queries(t->ikr, L->msg_query, PN_IK_CTRL, &t->q_msg[il]);
    }
    rc |= pn_tt_ikres_queries(t->ikr, m->out_query, 1u, &t->q_out) | pn_tt_ikres_gamma(t->ikr, m->out_norm, &t->g_out);
    for (int sl = 0; sl < hp->n_slot && rc == 0; sl++)
        rc |= pn_tt_ikres_history(t->ikr, &t->hist_a[sl]) | (mode == 2 ? pn_tt_ikres_history(t->ikr, &t->hist_f[sl]) : 0);
    rc |= pn_tt_activation_alloc(t->device, PN_IK_CTRL * ET, &t->msg4) | pn_tt_activation_alloc(t->device, ET, &t->head_x);
    if (rc != 0) {
        fprintf(stderr, "inkling2_tt: the stream's constants did not place\\n");
        return -1;
    }
    for (int j = 0; j < PN_IK_CTRL; j++)
        t->msg_v[j] = ik_tt_view(&t->msg4, (uint32_t)j * ET, ET);
    t->ikctl = getenv("PN_IK_TT_CTL") ? (int)strtol(getenv("PN_IK_TT_CTL"), NULL, 10) : 0;
    t->ikctl_norms = getenv("PN_IK_TT_CTL_NORMS") && strcmp(getenv("PN_IK_TT_CTL_NORMS"), "0") != 0;
    if (t->ikctl && (t->ikctl != 2 && t->ikctl != 3)) {
        fprintf(stderr, "inkling2_tt: PN_IK_TT_CTL is 2 or 3 (the pieces)\n");
        return -1;
    }
    if (t->ikctl) {
        if (pn_tt_activation_alloc(t->device, 2u * ET, &t->fg) != 0)
            return -1;
        t->fg_v[0] = ik_tt_view(&t->fg, 0u, ET);
        t->fg_v[1] = ik_tt_view(&t->fg, ET, ET);
        fprintf(stderr, "inkling2_tt: the FFN controller in ikres armed (PN_IK_TT_CTL=%d: x and the message at %s; "
                        "the controller's norms from the %s)\n",
                t->ikctl, t->ikctl == 3 ? "three pieces" : "h + m", t->ikctl_norms ? "pieces" : "bf16 strips");
    }
    t->stream = mode;
    t->m->token_fn = ik_tt_token;
    t->m->token_user = t;
    ik_tt_prefetch_embed(t->m);
    t->replay_on = getenv("PN_IK_TT_REPLAY") ? (int)strtol(getenv("PN_IK_TT_REPLAY"), NULL, 10) : 0;
    t->census = getenv("PN_IK_TT_CENSUS") && strcmp(getenv("PN_IK_TT_CENSUS"), "0") != 0;
    if (t->census)
        ik_tt_census(t, -1);
    t->bridge = getenv("PN_IK_TT_BRIDGE") ? (int)strtol(getenv("PN_IK_TT_BRIDGE"), NULL, 10) : 0;
    if (t->bridge)
        fprintf(stderr, "inkling2_tt: the bridge (level %d): the attention mix hands off to the visit's first norm%s\n",
                t->bridge, t->bridge >= 2 ? "; projections -> ikattn_pre -> W_o hand off on the card" : "");
    t->tbridge = getenv("PN_IK_TT_TOKEN_BRIDGE") ? (int)strtol(getenv("PN_IK_TT_TOKEN_BRIDGE"), NULL, 10) : 0;
    if (t->tbridge)
        fprintf(stderr, "inkling2_tt: the token bridge (level %d): the MoE's down handed to the post-MLP conv on the card\n",
                t->tbridge);
    t->actl = getenv("PN_IK_TT_ACTL") ? (int)strtol(getenv("PN_IK_TT_ACTL"), NULL, 10) : 0;
    t->actl_check = getenv("PN_IK_TT_ACTL_CHECK") && strcmp(getenv("PN_IK_TT_ACTL_CHECK"), "0") != 0;
    if (t->actl < 0 || t->actl > 2 || (t->actl && (!t->ikctl || !t->ikctl_norms || t->bridge))) {
        fprintf(stderr, "inkling2_tt: PN_IK_TT_ACTL is 1 or 2 and needs PN_IK_TT_CTL with PN_IK_TT_CTL_NORMS=1, no "
                        "bridge\n");
        return -1;
    }
    for (int il = 0; t->actl && il < hp->n_layer && rc == 0; il++) {
        const pn_ik_layer *L = &m->layers[il];

        if (!L->attn_query)
            continue;
        for (int j = 0; j < 3; j++) {
            rc |= pn_tt_ikres_gamma(
                t->ikr, hp->is_swa[il] ? L->attn_norm : j == 0 ? L->q_norm : j == 1 ? L->k_norm : L->v_norm,
                &t->g_attn[il][j]);
            if (t->actl >= 2 && !hp->is_swa[il])
                rc |= pn_tt_ikres_queries(t->ikr, L->attn_query + (size_t)j * (size_t)hp->n_embd, 1u,
                                          &t->q_attn1[il][j]);
        }
    }
    if (rc != 0) {
        fprintf(stderr, "inkling2_tt: the attention norms (ikres gammas) did not place\n");
        return -1;
    }
    if (t->actl)
        fprintf(stderr, "inkling2_tt: the attention side's controllers in ikres armed (PN_IK_TT_ACTL=%d: the q / k / v "
                        "inputs and messages at %s, their norms from the pieces, gates + attention norm one CTL%s%s)\n",
                t->actl, t->ikctl == 3 ? "three pieces" : "h + m",
                t->actl >= 2 ? "; off the loop visits each role's norm in its mix" : "",
                t->actl_check ? "; every CTL checked against its model" : "");
    {
        const char *ring = getenv("PN_IK_TT_SLOT_RING");

        if (t->replay_on == 2 && t->moe_bridge && ring && strcmp(ring, "0") != 0) {
            if (pn_tt_slot_ring_alloc(t->device, (uint32_t)hp->n_slot, &t->slot_ring) != 0) {
                fprintf(stderr, "inkling2_tt: the slot ring did not place\n");
                return -1;
            }
            t->slot_ring_on = (int)strtol(ring, NULL, 10) == 2 ? 2 : 1;
            t->ring_pending = -1;
            fprintf(stderr, "inkling2_tt: the slot ring armed (%d visits: each streamed visit's routing slot kept on the "
                            "card, read once after the token)\n", hp->n_slot);
        }
    }
    pn_tt_device_report_dram(t->device, mode == 2 ? "inkling2 stream on the card armed (mode 2: the MoE's conv there too)"
                                                  : "inkling2 stream on the card armed (mode 1)");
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

/* pn_ik_tt_attention: q (x 1/sqrt(head_dim) in fp32) and the aux operand (sinks, relative queries) up as three pieces,
 * K / V rows into the slot's cache, W_gate in0, the biased + sinked attention with sigmoid(gate) fused into its last
 * step, W_o: only W_o's row comes back. */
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
        const int hd = hp->head_dim, AT = (int)t->aux_view.tile_count / 3;
        const float scale = 1.0f / sqrtf((float)hd);

        for (int h = 0; h < hp->n_head; h++)
            for (int e = 0; e < hd; e++) {
                float p[3];

                pn_tt_ikattn_split3(q[h * hd + e] * scale, p);
                for (int u = 0; u < 3; u++)
                    t->q_host[(size_t)h * 3 * hd + (size_t)u * hd + e] = p[u];
            }
        memset(t->aux_logical, 0, (size_t)AT * IK_TT_TILE * sizeof(float));
        memcpy(t->aux_logical, sink, (size_t)hp->n_head * sizeof(float));
        memcpy(t->aux_logical + IK_TT_TILE, r, (size_t)NR * sizeof(float));
        for (int i = 0; i < AT; i++) /* logical tile i: tiles 3i + p its pieces */
            for (int c = 0; c < IK_TT_TILE; c++) {
                float p[3];

                pn_tt_ikattn_split3(t->aux_logical[i * IK_TT_TILE + c], p);
                for (int u = 0; u < 3; u++)
                    t->aux_host[(size_t)(3 * i + u) * IK_TT_TILE + c] = p[u];
            }
    }
    if ((step = "q up", pn_tt_activation_upload(t->device, &t->q_view, t->q_host, (uint32_t)(3 * QD))) != 0 ||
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
    t->aux_host = calloc((size_t)3u * AT * IK_TT_TILE, sizeof(float));
    t->aux_logical = calloc((size_t)AT * IK_TT_TILE, sizeof(float));
    t->q_host = calloc((size_t)3u * QT * IK_TT_TILE, sizeof(float));
    if (!t->aux_host || !t->aux_logical || !t->q_host ||
        pn_tt_activation_alloc(t->device, 3u * (QT + AT), &t->qa) != 0 ||
        pn_tt_activation_alloc(t->device, QT, &t->att_out) != 0 || pn_tt_activation_alloc(t->device, ET, &t->gin) != 0 ||
        pn_tt_activation_alloc(t->device, QT, &t->gate) != 0 || pn_tt_activation_alloc(t->device, QT, &t->scratch) != 0 ||
        pn_tt_activation_alloc(t->device, QT, &t->gated) != 0 || pn_tt_activation_alloc(t->device, ET, &t->wo_out) != 0)
        return -1;
    t->q_view = ik_tt_view(&t->qa, 0u, 3u * QT);       /* a head: its piece 0 tiles, then 1, then 2 */
    t->aux_view = ik_tt_view(&t->qa, 3u * QT, 3u * AT); /* piece triples */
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
/* PN_IK_TT_MOE_MIRRORS=N (default 1, off): the experts' A strips in N banks, mirrored late with 16 MiB kept free a
 * bank, so the 48 members (member m reads copy m % N) stop reading one bank. PN_IK_TT_MOE_MIRROR_STRIPS=down|up|both
 * (default both): down's A (`scaled`, the scale multiply's output: the elementwise members fan out) and gate/up's
 * (`normed`: written by ikres's FFN mix, the reduce residency's FFN norm on loop visits, or a host upload, each
 * fanning out from the replica table). */
static int ik_tt_moe_mirrors(pn_ik_tt *t) {
    const char *env = getenv("PN_IK_TT_MOE_MIRRORS"), *which = getenv("PN_IK_TT_MOE_MIRROR_STRIPS");
    const uint32_t wanted = env && *env ? (uint32_t)strtoul(env, NULL, 10) : 1u;
    const int down = !which || !*which || strcmp(which, "up") != 0, up = !which || !*which || strcmp(which, "down") != 0;
    const pn_tt_activation *strips[2];
    uint32_t n = 0;
    int copies[2] = {1, 1};

    t->mirror_check = getenv("PN_IK_TT_MOE_MIRRORS_CHECK") != NULL;
    if (wanted < 2u)
        return 0;
    if (down && t->card_scale) {
        copies[0] = pn_tt_activation_mirror_late(t->device, &t->scaled, wanted, 16ull * 1024ull * 1024ull);
        strips[n++] = &t->scaled;
    }
    if (up) {
        copies[1] = pn_tt_activation_mirror_late(t->device, &t->normed, wanted, 16ull * 1024ull * 1024ull);
        strips[n++] = &t->normed;
    }
    if (copies[0] < 0 || copies[1] < 0 ||
        pn_tt_publish_replica_map(t->device, strips, n, down && t->card_scale ? &t->scaled : NULL) != 0 ||
        (t->ikr && pn_tt_publish_replica_map_to(t->device, pn_tt_ikres_residency(t->ikr), "the ikres residency") != 0)) {
        fprintf(stderr, "inkling2_tt: PN_IK_TT_MOE_MIRRORS=%u: the experts' A was not mirrored\n", wanted);
        return -1;
    }
    t->moe_mirrors = (int)wanted;
    fprintf(stderr, "inkling2_tt: the experts' A mirrored: down's in %d banks, gate/up's in %d (%u asked)\n",
            copies[0], copies[1], wanted);
    return 0;
}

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

/* Inkling's 72 expert members (pn_ik_tt_env_defaults) */
#define IK_TT_MOE_CORES_DEFAULT                                                                                  \
    "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,"      \
    "38,39,40,41,42,43,44,45,46,47,64,65,66,67,68,69,70,76,77,78,79,80,81,113,114,115,116,117,118,119,136,137,"     \
    "138,139"

void pn_ik_tt_env_defaults(void) {
    /* Transport, measured bit-exact and fastest: streaming card reads, 84 register windows (the MoE + dense members'
     * working set). The MoE's completion pull (each member's done word zeroed at arm) and the pull on every eltwise /
     * reduce split (Inkling's stream never sets single_row, so the decode-only scope leaves them unpulled): bit-exact,
     * -12 ms a token together (measured 2026-12-31). An operator's own value wins (=0 turns each off). */
    setenv("FT_TT_STREAM_READS", "1", 0);
    setenv("FT_TT_UDRV_REGISTER_WINDOWS", "84", 0);
    setenv("PN_TT_MOE_PULL", "1", 0);
    setenv("PN_TT_GROUP_PULL", "2", 0);
    /* Each layer's experts over 3 DRAM banks (pn_tt_moe_place_split): a visit's weight reads stop queueing on one bank
     * (6 banks: 4.91 -> 5.30 tok/s, measured 2027-01-01); at 72 members 3 parts of 12 pairs keep every member's 4-pair
     * run in one part (one descriptor, not two): bit-exact, 6.06 -> 6.13 tok/s (measured 2027-01-01). */
    setenv("PN_TT_MOE_EXPERT_BANKS", "3", 0);
    /* Each KV group's 3 Q heads over 3 ikattn members (pn_tt_ikattn), on one TLB window a core (foundry
     * FT_TT_UDRV_ONE_BANK: the 16 more members do not fit the two-bank window budget): bit-exact, 5.29 -> 5.67 tok/s
     * (measured 2027-01-01). */
    setenv("PN_IK_TT_ATTN_SPLIT", "3", 0);
    setenv("FT_TT_UDRV_ONE_BANK", "1", 0);
    /* The experts read each A tile's row 0 only (foundry FT_TT_MOE_A_ROW0): 64 B a tile on every column pass instead
     * of 2 KB; bit-exact (measured 2027-01-01). */
    setenv("PN_TT_MOE_A_ROW0", "1", 0);
    /* 72 expert members: every member 4 gate/up pairs of the 288 and 1 down column of the 72, so a visit's busiest
     * member does 864 weight tiles, not 1,440 (48 members). The cores are clear of every other role's (the eltwise
     * split's 48, 49, 112; ikattn 50-57 and 120-135; ikres 63; dense 96-111) and need one TLB window a core;
     * bit-exact, +7.4% (measured 2027-01-01). PN_TT_MOE_CORE_LIST set by the operator wins. */
    setenv("PN_TT_MOE_CORE_LIST", IK_TT_MOE_CORES_DEFAULT, 0);
    /* Each token one streamed segment set on the puller (PN_IK_TT_REPLAY=2): the host's queue writes go to the card in
     * chunks and its completion polls become the puller's on-card AWAITs; the same descriptors in the same order.
     * The puller on core 92 (clear of every role's; the device default 89 is a reduce member). Bit-exact, 6.05 -> 6.68
     * tok/s (measured 2027-01-02). */
    setenv("PN_IK_TT_REPLAY", "2", 0);
    setenv("PN_TT_PULLER_CORE", IK_TT_PULLER_CORE_DEFAULT, 0);
}

int pn_ik_tt_moe_bridge_on(int card_scale) {
    const char *v = getenv("PN_IK_TT_MOE_BRIDGE");

    /* default on: bit-exact, -3.4 ms a token (measured 2026-12-31); =0 awaits every step */
    return card_scale && !(v && strcmp(v, "0") == 0);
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
    pn_ik_tt_env_defaults();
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
    t->moe_bridge = pn_ik_tt_moe_bridge_on(t->card_scale);
    if (t->moe_bridge)
        fprintf(stderr, "inkling2_tt: the MoE bridge armed (gate/up -> scale -> down on the card, one await a "
                        "visit)\n");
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
    if (t->card_scale && ik_tt_moe_mirrors(t) != 0)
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
    if (t->m && t->m->token_user == t) {
        t->m->token_fn = NULL;
        t->m->token_user = NULL;
    }
    if (t->m && t->m->replay_user == t) {
        t->m->replay_mix = NULL;
        t->m->replay_route = NULL;
        t->m->replay_user = NULL;
    }
    pn_tt_ikres_release(t->ikr);
    free(t->host_e);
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
    if (t->moe_bridge) {
        uint64_t bridged, refused[3];

        pn_tt_moe_bridge_counts(t->device, &bridged, refused);
        fprintf(stderr, "inkling2_tt: the MoE bridge: %llu visits bridged, %llu awaited unbridged (no pull %llu, the "
                        "scale split unpulled %llu, eltwise not ready %llu)\n", (unsigned long long)bridged,
                (unsigned long long)(refused[0] + refused[1] + refused[2]), (unsigned long long)refused[0],
                (unsigned long long)refused[1], (unsigned long long)refused[2]);
    }
    if (t->mirror_check)
        fprintf(stderr, "inkling2_tt: mirror check: %llu strips read back, %llu with a mirror unequal to its primary\n",
                (unsigned long long)t->mirror_checked, (unsigned long long)t->mirror_bad);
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
    if (t->actl)
        fprintf(stderr, "inkling2_tt: the attention controllers in ikres: %llu CTLs; check: %llu of %llu outputs equal "
                        "to the model%s\n", (unsigned long long)t->actl_calls, (unsigned long long)t->actl_equal,
                (unsigned long long)t->actl_n, t->actl_check ? "" : " (not checked)");
    if (t->attn_calls)
        fprintf(stderr, "inkling2_tt: attention by step, ms/token: projections (+ uploads) %.2f, gate + ikattn_pre %.2f, "
                        "W_o %.2f, W_o row down %.2f\n", 1e3 * t->vis_proj_s / tokens, 1e3 * t->vis_attn_s / tokens,
                1e3 * t->vis_wo_s / tokens, 1e3 * t->vis_down_s / tokens);
    if (t->stream) {
        uint64_t runs;
        double secs, sum = 0.0;

        pn_tt_ikres_stats(t->ikr, &runs, &secs);
        for (int k = 0; k < IK_ST_N; k++)
            sum += t->st_s[k];
        fprintf(stderr, "inkling2_tt: stream on the card (%s): %.1f ms/token over the visits; ikres %llu descriptors, "
                        "%.2f ms/token\n", t->stream == 2 ? "mode 2" : "mode 1", 1e3 * sum / tokens,
                (unsigned long long)runs, 1e3 * secs / tokens);
        if (t->bridge)
            fprintf(stderr, "inkling2_tt: the bridge: %llu mix hand-offs proven on the card\n",
                    (unsigned long long)pn_tt_ikres_hand_offs(t->ikr));
        if (t->tbridge)
            fprintf(stderr, "inkling2_tt: the token bridge: %llu downs proven by the post-MLP conv, %llu awaited\n",
                    (unsigned long long)t->tb_handed, (unsigned long long)t->tb_awaited);
        for (int k = 0; k < IK_ST_N; k++)
            fprintf(stderr, "inkling2_tt:   %-28s %8.2f ms/token\n", ik_st_name[k], 1e3 * t->st_s[k] / tokens);
        fprintf(stderr, "inkling2_tt:   visit by step: projections %.2f, gate + ikattn_pre %.2f, W_o %.2f\n",
                1e3 * t->vis_proj_s / tokens, 1e3 * t->vis_attn_s / tokens, 1e3 * t->vis_wo_s / tokens);
        if (t->census) { /* busy in cycles >> 4 at the card's 1350 MHz wall clock */
            const double ms = 16.0 / 1.35e9 * 1e3 / tokens;

            fprintf(stderr, "inkling2_tt: census, ms/token (busiest core of each role; descriptors / token):\n");
            for (int k = 0; k < IK_ST_N; k++) {
                fprintf(stderr, "inkling2_tt:   %-28s host %8.2f", ik_st_name[k], 1e3 * t->st_s[k] / tokens);
                for (int role = 0; role < IK_CEN_ROLES; role++)
                    fprintf(stderr, "  %s %6.2f (%5.1f)", ik_cen_name[role], ms * (double)t->cen_busy[k][role],
                            (double)t->cen_desc[k][role] / tokens);
                fprintf(stderr, "\n");
            }
        }
    }
    if (t->icensus > 0) {
        const char *names[IK_IC_N];
        double wall[IK_IC_N];

        for (int k = 0; k < IK_ST_N; k++) {
            names[k] = ik_st_name[k];
            wall[k] = t->st_s[k];
        }
        names[IK_ST_VISIT] = "visit (rest)";
        wall[IK_ST_VISIT] -= t->vis_proj_s + t->vis_attn_s + t->vis_wo_s;
        names[IK_IC_PROJ] = "visit: projections";
        wall[IK_IC_PROJ] = t->vis_proj_s;
        names[IK_IC_ATTN] = "visit: gate + ikattn_pre";
        wall[IK_IC_ATTN] = t->vis_attn_s;
        names[IK_IC_WO] = "visit: W_o";
        wall[IK_IC_WO] = t->vis_wo_s;
        pn_tt_issue_census_report("inkling2_tt: issue ", names, IK_IC_N, wall, tokens);
    }
    if (t->replay_on == 1)
        pn_tt_dispatch_report();
    if (t->replay_on == 2) {
        fprintf(stderr, "inkling2_tt: streamed tokens %llu, refused %llu, host-issued after an idle gap %llu\n",
                (unsigned long long)t->stream_tokens, (unsigned long long)t->stream_refused,
                (unsigned long long)t->stream_warm);
        pn_tt_dispatch_stream_report(tokens);
        if (t->slot_ring_on)
            fprintf(stderr, "inkling2_tt: slot ring: %llu tokens, %.1f visits a token kept on the card\n",
                    (unsigned long long)t->ring_tokens,
                    t->ring_tokens ? (double)t->ring_visits / (double)t->ring_tokens : 0.0);
    }
    pn_tt_ikattn_report(t->attn, tokens);
    pn_tt_moe_report(t->device, tokens);
}

#endif /* USE_TT */
