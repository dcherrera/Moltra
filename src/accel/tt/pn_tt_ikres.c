/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_ikres.c
 * @brief  Inkling 2's residual stream on the card (see pn_tt_ikres.h).
 * @status New 2026-12-24.
 * @issues None
 * @todo   None
 */
#ifdef USE_TT

#include "pn_tt_ikres.h"
#include "pn_tt_replica_map.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pn_tt_device_internal.h"
#include "pn_tt_fp32_strip.h"
#include "tt/ft_tt_op_ikres.h"

#define IKRES_PROGRAM "ikres"
#define IKRES_CORE_ENV "PN_IK_TT_STREAM_CORE"
#define IKRES_CORE_DEFAULT 63u /* beside the MoE (0-47), the eltwise split (48, 49, 58-62, 112), ikattn (50-57) */
#define IKRES_MIX32_ENV "PN_IK_TT_MIX32" /* 1: every depth mix at three pieces throughout (kIrFlagMix32) */

struct pn_tt_ikres {
    pn_tt_device *device;
    uint32_t strip_tiles, vector_tiles, vectors;
    pn_tt_residency member;
    uint32_t core;   /* the member's core (its re-arm) */
    uint32_t mix32;  /* PN_IK_TT_MIX32 at arm */
    uint64_t rearms; /* re-arms after an idle retire */
    ft_tt_buffer pool, constants, vbuf; /* vbuf: ADD's uploaded v */
    uint16_t *host;                     /* one vector's (or the largest constant's) tiles */
    size_t host_values;
    uint64_t runs;
    double run_s;
    int defer;          /* the next descriptor goes out without its await (pn_tt_ikres_defer_next) */
    int pending;        /* one went out unawaited: a hand-off or an await owes it */
    int handed;         /* its completion is the reduce's gate (pn_tt_ikres_hand_off) */
    uint64_t hand_offs; /* hand-offs proven by the reduce */
    int gated;            /* the next descriptor carries a producer's gate (pn_tt_ikres_gate_next) */
    uint64_t gate_rearms; /* `rearms` when it was armed: a re-arm drops the gate */
};

static double ikr_now(void) {
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static ft_tt_op_operand ikr_operand(const pn_tt_ikres *r, uint32_t bank, uint32_t address) {
    ft_tt_op_operand o;

    o.x = (uint16_t)r->device->dram[bank].x;
    o.y = (uint16_t)r->device->dram[bank].y;
    o.address = address;
    o.tile_bytes = PN_TT_TILE_BF16;
    return o;
}

static ft_tt_op_ikres_common ikr_common(const pn_tt_ikres *r) {
    ft_tt_op_ikres_common c;

    memset(&c, 0, sizeof(c));
    c.strip_tiles = r->strip_tiles;
    c.constants = ikr_operand(r, r->constants.logical_bank, (uint32_t)r->constants.address);
    c.pool = ikr_operand(r, r->pool.logical_bank, (uint32_t)r->pool.address);
    c.self_x = r->member.core_x;
    c.self_y = r->member.core_y;
    /* RED PROOFS: ikres_lo the mix's rows at bf16 (their lo pieces zeroed); ikres_mask every mix over the pool's
     * stale rows too (the mask of eight rows whatever the row count) */
    c.red = (pn_tt_red("ikres_lo") ? 1u : 0u) | (pn_tt_red("ikres_mask") ? 4u : 0u);
    c.mix32 = r->mix32;
    return c;
}

/* `tiles` tiles of host bf16 into a new DRAM buffer. */
static int ikr_place(pn_tt_ikres *r, const uint16_t *tiles, uint32_t count, pn_tt_ikres_buffer *out) {
    ft_tt_buffer b;
    const size_t bytes = (size_t)count * PN_TT_TILE_BF16;

    if (pn_tt_dram_alloc_any(r->device, bytes, &b) != 0 ||
        pn_tt_write_dram(r->device, b.logical_bank, (uint32_t)b.address, tiles, bytes) != 0)
        return -1;
    out->bank = b.logical_bank;
    out->address = (uint32_t)b.address;
    return 0;
}

/* The program on its core, the circular buffers, started (the arm's, and an idle retire's re-arm). */
static int ikr_arm_member(pn_tt_ikres *r) {
    ft_tt_op_ikres_residency residency;
    ft_tt_launch_cb_entry placed[FT_TT_OP_IKRES_CB_COUNT];

    residency.strip_tiles = r->strip_tiles;
    if (!pn_tt_prepare_family_on_core(r->device, &r->member, IKRES_PROGRAM, "ikres", IKRES_CORE_ENV, r->core,
                                      PN_TT_ONCARD_TRIAD_MASK))
        return -1;
    if (ft_tt_op_ikres_place_cbs(&residency, placed, r->member.cb_buffer, sizeof(r->member.cb_buffer),
                                 &r->member.cb_mask) != FT_TT_OK) {
        fprintf(stderr, "pn_tt: the ikres circular buffers do not fit (%zu B)\n", ft_tt_op_ikres_l1_bytes(&residency));
        pn_tt_residency_release(&r->member);
        return -1;
    }
    return pn_tt_start_family(&r->member) ? 0 : -1;
}

static int ikr_run(pn_tt_ikres *r, const uint32_t words[FT_TT_OP_IKRES_WORDS]) {
    const double t0 = ikr_now();
    const int defer = r->defer;

    r->defer = 0;
    if (r->pending && pn_tt_ikres_hand_off_done(r, 0) != 0) /* an earlier descriptor still owed */
        return -1;
    /* idle-retired (a serve between requests): armed again on its core, its replica table put back */
    if (!pn_tt_residency_enqueue_ready(&r->member)) {
        if (r->gated) { /* the re-arm would drop the gate: this descriptor would not wait for its producer */
            fprintf(stderr, "pn_tt: ikres: a gated descriptor found the residency retired\n");
            return -1;
        }
        pn_tt_residency_release(&r->member);
        if (ikr_arm_member(r) != 0 ||
            pn_tt_publish_replica_map_to(r->device, &r->member, "the ikres residency") != 0) {
            fprintf(stderr, "pn_tt: ikres did not re-arm on core %u\n", r->core);
            return -1;
        }
        r->member.last_alive_seconds = 0.0; /* just armed: no idle retire before its first completion */
        r->rearms++;
    }
    if (defer) {
        if (pn_tt_residency_enqueue(&r->member, FT_TT_QUEUE_OP_ATTENTION, words, 1u) != 0) {
            fprintf(stderr, "pn_tt: ikres: a descriptor (mode %u) did not issue\n", words[0] & 0xFFu);
            return -1;
        }
        r->pending = 1;
        r->runs++;
        r->run_s += ikr_now() - t0;
        return 0;
    }
    if (pn_tt_residency_enqueue(&r->member, FT_TT_QUEUE_OP_ATTENTION, words, 1u) != 0 ||
        pn_tt_residency_await(&r->member, PN_TT_OP_TIMEOUT_MS) != 0) {
        fprintf(stderr, "pn_tt: ikres: a descriptor (mode %u) did not complete\n", words[0] & 0xFFu);
        return -1;
    }
    r->runs++;
    r->run_s += ikr_now() - t0;
    return 0;
}

pn_tt_ikres *pn_tt_ikres_arm(pn_tt_device *device, uint32_t strip_tiles, uint32_t vectors, float eps_norm,
                             float conv_scale) {
    pn_tt_ikres *r;
    const char *env = getenv(IKRES_CORE_ENV);
    const uint32_t core = env && *env ? (uint32_t)strtoul(env, NULL, 0) : IKRES_CORE_DEFAULT;

    if (!device || !strip_tiles || strip_tiles > 96u || !vectors || vectors > 255u ||
        !pn_tt_program_is_present(IKRES_PROGRAM)) {
        fprintf(stderr, "pn_tt: ikres refused (shape, or no `%s` program in this build)\n", IKRES_PROGRAM);
        return NULL;
    }
    r = calloc(1, sizeof(*r));
    if (!r)
        return NULL;
    r->device = device;
    r->strip_tiles = strip_tiles;
    r->mix32 = getenv(IKRES_MIX32_ENV) && strcmp(getenv(IKRES_MIX32_ENV), "0") != 0 ? 1u : 0u;
    if (r->mix32)
        fprintf(stderr, "pn_tt: ikres: the depth mixes at three pieces (%s)\n", IKRES_MIX32_ENV);
    r->vector_tiles = ft_tt_op_ikres_vector_tiles(strip_tiles);
    r->vectors = vectors;
    r->host_values = (size_t)3u * strip_tiles * FT_TT_OP_IKRES_TILE_VALUES; /* >= the taps, queries, gamma */
    if ((size_t)ft_tt_op_ikres_const_tiles() * FT_TT_OP_IKRES_TILE_VALUES > r->host_values)
        r->host_values = (size_t)ft_tt_op_ikres_const_tiles() * FT_TT_OP_IKRES_TILE_VALUES;
    r->host = calloc(r->host_values, sizeof(uint16_t));
    if (!r->host ||
        pn_tt_dram_alloc_any(device, (size_t)vectors * r->vector_tiles * PN_TT_TILE_BF16, &r->pool) != 0 ||
        pn_tt_zero_dram(device, r->pool.logical_bank, (uint32_t)r->pool.address,
                        (size_t)vectors * r->vector_tiles * PN_TT_TILE_BF16) != 0 ||
        pn_tt_dram_alloc_any(device, (size_t)r->vector_tiles * PN_TT_TILE_BF16, &r->vbuf) != 0)
        goto fail;
    ft_tt_op_ikres_build_constants(strip_tiles, 1e-6f, eps_norm, conv_scale, r->host);
    if (pn_tt_dram_alloc_any(device, (size_t)ft_tt_op_ikres_const_tiles() * PN_TT_TILE_BF16, &r->constants) != 0 ||
        pn_tt_write_dram(device, r->constants.logical_bank, (uint32_t)r->constants.address, r->host,
                         (size_t)ft_tt_op_ikres_const_tiles() * PN_TT_TILE_BF16) != 0)
        goto fail;
    r->core = core;
    if (ikr_arm_member(r) != 0)
        goto fail;
    fprintf(stderr, "pn_tt: ikres on the card — core %u, E %u, a pool of %u stream vectors (%.1f MiB)\n", core,
            32u * strip_tiles, vectors,
            (double)vectors * r->vector_tiles * PN_TT_TILE_BF16 / (1024.0 * 1024.0));
    return r;
fail:
    fprintf(stderr, "pn_tt: ikres did not arm\n");
    pn_tt_ikres_release(r);
    return NULL;
}

const pn_tt_residency *pn_tt_ikres_residency(const pn_tt_ikres *r) {
    return r ? &r->member : NULL;
}

void pn_tt_ikres_release(pn_tt_ikres *r) {
    if (!r)
        return;
    if (r->member.core_x || r->member.core_y)
        pn_tt_residency_release(&r->member);
    free(r->host);
    free(r);
}

int pn_tt_ikres_put(pn_tt_ikres *r, uint32_t v, const float *x) {
    if (v >= r->vectors || (r->pending && pn_tt_ikres_hand_off_done(r, 0) != 0))
        return -1;
    ft_tt_op_ikres_build_vector(x, r->strip_tiles, r->host);
    return pn_tt_write_dram(r->device, r->pool.logical_bank,
                            (uint32_t)r->pool.address + v * r->vector_tiles * PN_TT_TILE_BF16, r->host,
                            (size_t)r->vector_tiles * PN_TT_TILE_BF16);
}

int pn_tt_ikres_get(pn_tt_ikres *r, uint32_t v, float *x) {
    if (v >= r->vectors || (r->pending && pn_tt_ikres_hand_off_done(r, 0) != 0) ||
        pn_tt_read_dram(r->device, r->pool.logical_bank, (uint32_t)r->pool.address + v * r->vector_tiles * PN_TT_TILE_BF16,
                        r->host, (size_t)r->vector_tiles * PN_TT_TILE_BF16) != 0)
        return -1;
    ft_tt_op_ikres_read_vector(r->host, r->strip_tiles, x);
    return 0;
}

int pn_tt_ikres_taps(pn_tt_ikres *r, const float *w, pn_tt_ikres_buffer *out) {
    const uint32_t dt = ft_tt_op_ikres_dense_tiles(r->strip_tiles);
    uint16_t *t = calloc((size_t)12u * dt * FT_TT_OP_IKRES_TILE_VALUES, sizeof(uint16_t));
    int rc;

    if (!t)
        return -1;
    ft_tt_op_ikres_build_taps(w, r->strip_tiles, t);
    rc = ikr_place(r, t, 12u * dt, out);
    free(t);
    return rc;
}

int pn_tt_ikres_queries(pn_tt_ikres *r, const float *q, uint32_t nq, pn_tt_ikres_buffer *out) {
    if (nq == 0u || nq > FT_TT_OP_IKRES_MAX_QUERIES)
        return -1;
    ft_tt_op_ikres_build_queries(q, nq, r->strip_tiles, r->host);
    return ikr_place(r, r->host, 3u * nq * ft_tt_op_ikres_dense_tiles(r->strip_tiles), out);
}

int pn_tt_ikres_gamma(pn_tt_ikres *r, const float *gamma, pn_tt_ikres_buffer *out) {
    ft_tt_op_ikres_build_gamma(gamma, r->strip_tiles, r->host);
    return ikr_place(r, r->host, 3u * ft_tt_op_ikres_dense_tiles(r->strip_tiles), out);
}

int pn_tt_ikres_history(pn_tt_ikres *r, pn_tt_ikres_buffer *out) {
    ft_tt_buffer b;
    const size_t bytes = (size_t)3u * ft_tt_op_ikres_dense_tiles(r->strip_tiles) * PN_TT_TILE_BF16;

    if (pn_tt_dram_alloc_any(r->device, bytes, &b) != 0)
        return -1;
    out->bank = b.logical_bank;
    out->address = (uint32_t)b.address;
    return pn_tt_ikres_zero_history(r, out);
}

int pn_tt_ikres_zero_history(pn_tt_ikres *r, const pn_tt_ikres_buffer *h) {
    return pn_tt_zero_dram(r->device, h->bank, h->address,
                           (size_t)3u * ft_tt_op_ikres_dense_tiles(r->strip_tiles) * PN_TT_TILE_BF16);
}

int pn_tt_ikres_conv(pn_tt_ikres *r, uint32_t cur, uint32_t out, int residual, const pn_tt_activation *x,
                     const pn_tt_ikres_buffer *taps, const pn_tt_ikres_buffer *hist, const uint32_t order[3]) {
    const ft_tt_op_ikres_common c = ikr_common(r);
    const ft_tt_op_operand xo = pn_tt_operand(r->device, x), to = ikr_operand(r, taps->bank, taps->address),
                           ho = ikr_operand(r, hist->bank, hist->address);
    uint32_t words[FT_TT_OP_IKRES_WORDS];

    if (cur >= r->vectors || out >= r->vectors || x->tile_count < r->strip_tiles ||
        ft_tt_op_ikres_conv_words(&c, cur, out, residual, &xo, &to, &ho, order, words) != FT_TT_OK)
        return -1;
    return ikr_run(r, words);
}

int pn_tt_ikres_conv_at(pn_tt_ikres *r, uint32_t cur, uint32_t out, int residual, const pn_tt_activation *x,
                        const pn_tt_ikres_buffer *taps, const pn_tt_ikres_buffer *hist, uint32_t step) {
    const ft_tt_op_ikres_common c = ikr_common(r);
    const ft_tt_op_operand xo = pn_tt_operand(r->device, x), to = ikr_operand(r, taps->bank, taps->address),
                           ho = ikr_operand(r, hist->bank, hist->address);
    uint32_t words[FT_TT_OP_IKRES_WORDS];

    if (cur >= r->vectors || out >= r->vectors || x->tile_count < r->strip_tiles ||
        ft_tt_op_ikres_conv_words_at(&c, cur, out, residual, &xo, &to, &ho, step, words) != FT_TT_OK)
        return -1;
    return ikr_run(r, words);
}

int pn_tt_ikres_add(pn_tt_ikres *r, uint32_t cur, uint32_t out, const float *v) {
    const ft_tt_op_ikres_common c = ikr_common(r);
    const ft_tt_op_operand vo = ikr_operand(r, r->vbuf.logical_bank, (uint32_t)r->vbuf.address);
    uint32_t words[FT_TT_OP_IKRES_WORDS];

    if (cur >= r->vectors || out >= r->vectors)
        return -1;
    ft_tt_op_ikres_build_vector(v, r->strip_tiles, r->host);
    if (pn_tt_write_dram(r->device, r->vbuf.logical_bank, (uint32_t)r->vbuf.address, r->host,
                         (size_t)r->vector_tiles * PN_TT_TILE_BF16) != 0 ||
        ft_tt_op_ikres_add_words(&c, cur, out, &vo, words) != FT_TT_OK)
        return -1;
    return ikr_run(r, words);
}

int pn_tt_ikres_mix(pn_tt_ikres *r, const uint32_t *rows, uint32_t nr, uint32_t nq, const pn_tt_ikres_buffer *queries,
                    const pn_tt_ikres_buffer *gamma, const pn_tt_activation *outputs) {
    const ft_tt_op_ikres_common c = ikr_common(r);
    const ft_tt_op_operand qo = ikr_operand(r, queries->bank, queries->address),
                           go = gamma ? ikr_operand(r, gamma->bank, gamma->address) : qo,
                           oo = pn_tt_operand(r->device, outputs);
    uint32_t words[FT_TT_OP_IKRES_WORDS];

    for (uint32_t i = 0; i < nr; i++)
        if (rows[i] >= r->vectors)
            return -1;
    if (outputs->tile_count < nq * r->strip_tiles ||
        ft_tt_op_ikres_mix_words(&c, rows, nr, nq, &qo, gamma ? &go : NULL, &oo, r->strip_tiles * PN_TT_TILE_BF16,
                                 words) != FT_TT_OK)
        return -1;
    return ikr_run(r, words);
}

int pn_tt_ikres_mix_pool(pn_tt_ikres *r, const uint32_t *rows, uint32_t nr, uint32_t nq, const pn_tt_ikres_buffer *queries,
                         const pn_tt_activation *outputs, uint32_t pool_out) {
    const ft_tt_op_ikres_common c = ikr_common(r);
    const ft_tt_op_operand qo = ikr_operand(r, queries->bank, queries->address), oo = pn_tt_operand(r->device, outputs);
    uint32_t words[FT_TT_OP_IKRES_WORDS];

    for (uint32_t i = 0; i < nr; i++)
        if (rows[i] >= r->vectors)
            return -1;
    if (pool_out + nq > r->vectors || outputs->tile_count < nq * r->strip_tiles ||
        ft_tt_op_ikres_mix_pool_words(&c, rows, nr, nq, &qo, &oo, r->strip_tiles * PN_TT_TILE_BF16, pool_out, words) !=
            FT_TT_OK)
        return -1;
    return ikr_run(r, words);
}

int pn_tt_ikres_ctl(pn_tt_ikres *r, uint32_t x, uint32_t msg, const pn_tt_activation *gates,
                    const pn_tt_ikres_buffer *gamma, int three, const pn_tt_activation *out) {
    ft_tt_op_ikres_common c = ikr_common(r);
    const ft_tt_op_operand go = pn_tt_operand(r->device, gates), mo = ikr_operand(r, gamma->bank, gamma->address),
                           oo = pn_tt_operand(r->device, out);
    uint32_t words[FT_TT_OP_IKRES_WORDS];

    c.mix32 = three ? 1u : 0u;
    /* RED PROOF: ikres_ctl_gain the gain gate dropped (kIrRedCtlGain) */
    c.red |= pn_tt_red("ikres_ctl_gain") ? 16u : 0u;
    if (x >= r->vectors || msg >= r->vectors || gates->tile_count < 2u * r->strip_tiles ||
        out->tile_count < r->strip_tiles || ft_tt_op_ikres_ctl_words(&c, x, msg, &go, &mo, &oo, words) != FT_TT_OK)
        return -1;
    return ikr_run(r, words);
}

void pn_tt_ikres_set_mix32(pn_tt_ikres *r, int on) {
    if (r)
        r->mix32 = on ? 1u : 0u;
}

void pn_tt_ikres_stats(const pn_tt_ikres *r, uint64_t *runs, double *seconds) {
    *runs = r ? r->runs : 0u;
    *seconds = r ? r->run_s : 0.0;
}

int pn_tt_ikres_busy(const pn_tt_ikres *r, uint32_t w[4]) {
    return r ? pn_tt_queue_busy(r->device, &r->member.queue, w) : -1;
}

/* Reduce member m's residency: 0 the device's reduce, m > 0 the column split's extra members. */
static pn_tt_residency *ikr_reduce_member(pn_tt_device *d, uint32_t m) {
    return m == 0u ? &d->reduce : &d->reduce_member[m - 1u];
}

static void ikr_clear_reduce_gates(pn_tt_device *d) {
    for (uint32_t m = 0; m < (d->reduce_members > 1u ? d->reduce_members : 1u); m++)
        ikr_reduce_member(d, m)->gate_set = false;
}

void pn_tt_ikres_defer_next(pn_tt_ikres *r) {
    if (r)
        r->defer = 1;
}

int pn_tt_ikres_hand_off(pn_tt_ikres *r) {
    pn_tt_device *d;

    if (!r || !r->pending || r->handed)
        return 0;
    d = r->device;
    /* every reduce member: a column split's members each read the mix's output (one producer, several consumers) */
    for (uint32_t m = 0; m < (d->reduce_members > 1u ? d->reduce_members : 1u); m++)
        if (pn_tt_residency_gate_next(ikr_reduce_member(d, m), &r->member) != 0) {
            ikr_clear_reduce_gates(d);
            return pn_tt_ikres_hand_off_done(r, 0);
        }
    r->handed = 1;
    return 0;
}

int pn_tt_ikres_hand_off_done(pn_tt_ikres *r, int consumer_ok) {
    if (!r || !r->pending)
        return 0;
    if (r->handed && r->device->reduce.gate_set) /* member 0 took no descriptor: nothing is proven */
        consumer_ok = 0;
    if (r->handed)
        ikr_clear_reduce_gates(r->device); /* a split member a narrow norm skipped keeps none */
    r->pending = 0;
    if (r->handed && consumer_ok) {
        r->handed = 0;
        r->hand_offs++;
        pn_tt_residency_mark_settled(&r->member);
        return 0;
    }
    r->handed = 0;
    if (pn_tt_residency_await(&r->member, PN_TT_OP_TIMEOUT_MS) != 0) {
        fprintf(stderr, "pn_tt: ikres: a deferred descriptor did not complete\n");
        return -1;
    }
    return 0;
}

uint64_t pn_tt_ikres_hand_offs(const pn_tt_ikres *r) {
    return r ? r->hand_offs : 0u;
}

int pn_tt_ikres_gate_next(pn_tt_ikres *r, const pn_tt_residency *producer) {
    if (!r || !producer || r->gated || pn_tt_residency_retire_due(&r->member))
        return -1;
    /* RED PROOF ikres_gate_drop: no gate written, the caller's await still skipped (the descriptor races its producer) */
    if (!pn_tt_red("ikres_gate_drop") && pn_tt_residency_gate_next(&r->member, producer) != 0)
        return -1;
    r->gated = 1;
    r->gate_rearms = r->rearms;
    return 0;
}

int pn_tt_ikres_gate_done(pn_tt_ikres *r, int consumer_ok) {
    int taken;

    if (!r || !r->gated)
        return 0;
    taken = !r->member.gate_set && r->rearms == r->gate_rearms;
    r->member.gate_set = false;
    r->gated = 0;
    return consumer_ok && taken;
}

#endif /* USE_TT */
