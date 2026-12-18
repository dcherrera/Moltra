/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen35moe_cuda_devxfer.c
 * @brief  qwen35moe K80 decode: stream-ordered die-to-die hand-off and position uploads.
 *
 * @status Lever (K80 decode). QWEN35_DEV_HANDOFF=1 turns it on; default off.
 * @issues None
 * @todo   None
 *
 * WHY. The blocking hand-off syncs the sending die, copies, then syncs the receiving die, and
 * each die's position upload is a blocking copy (it waits for that die's whole stream). So the
 * host issues a die's segment only after the die before it has drained: the receiving die starts
 * a host round trip late every step.
 *
 * HOW. Each copy site (source context, destination buffer) owns two events and, without a peer
 * link, a pinned host slot. Peer copy: the destination stream records `free` (its earlier work on
 * dst is queued before it), the source stream waits on it, copies to the peer and records
 * `ready`; the destination stream waits on `ready`. Without a peer link: the source stream waits
 * until the slot's previous content was read (`done`), reads into the slot (async), records
 * `ready`; the destination waits on `ready`, writes from the slot (async) and records `done`. An
 * upload: the host waits on the slot's `done` (the previous upload from it has run; normally long
 * since), writes the slot, queues the async write and records `done`. Same bytes in the same
 * stream order as the blocking path, so the same bits; only the host stops waiting.
 *
 * Test only: QWEN35_DEV_HANDOFF_RED=nowait drops the destination's wait on `ready` (the receiving
 * die may read the residual stream before it arrives): the rows must change.
 */
#ifdef USE_CUDA

#include "qwen35moe_cuda_devxfer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DX_SLOTS 32

typedef struct {
    fc_cuda_ctx *src_ctx;    /* NULL: an upload */
    fc_cuda_ctx *dst_ctx;
    const fc_buffer *dst;
    int peer;
    void *host;              /* pinned; NULL for a peer copy */
    size_t cap;
    fc_event *ready;         /* on src_ctx: the bytes are in the slot / at dst */
    fc_event *done;          /* on dst_ctx: dst's earlier work queued (peer) / the slot read */
    int used;
} dx_slot;

struct qw_dx {
    int warned;
    dx_slot s[DX_SLOTS];
    int n;
};

int qw_dx_env_on(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QWEN35_DEV_HANDOFF");
        v = e && e[0] == '1';
    }
    return v;
}

/* QWEN35_DEV_HANDOFF_RED=nowait (read once): the red that must change the rows. */
static int dx_red_nowait(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("QWEN35_DEV_HANDOFF_RED");
        v = e && strcmp(e, "nowait") == 0;
    }
    return v;
}

/* The destination stream waits on ev (skipped by the red). */
static int dst_wait(fc_cuda_ctx *dst_ctx, fc_event *ev)
{
    return dx_red_nowait() ? 0 : fc_event_wait_ctx(dst_ctx, ev);
}

qw_dx *qw_dx_new(void)
{
    return calloc(1, sizeof(qw_dx));
}

static void slot_free(dx_slot *x)
{
    if (x->done && x->used)
        fc_event_sync(x->done);
    if (x->ready && x->used)
        fc_event_sync(x->ready);
    fc_event_free(x->ready);
    fc_event_free(x->done);
    if (x->host)
        fc_host_free(x->dst_ctx, x->host);
    memset(x, 0, sizeof(*x));
}

void qw_dx_free(qw_dx *x)
{
    if (!x)
        return;
    for (int i = 0; i < x->n; i++)
        slot_free(&x->s[i]);
    free(x);
}

/* The slot of (src_ctx, dst), with a host area of at least bytes unless peer, or NULL. */
static dx_slot *slot_of(qw_dx *D, fc_cuda_ctx *src_ctx, fc_cuda_ctx *dst_ctx,
                        const fc_buffer *dst, size_t bytes, int peer)
{
    dx_slot *x = NULL;
    for (int i = 0; i < D->n && !x; i++)
        if (D->s[i].src_ctx == src_ctx && D->s[i].dst == dst && D->s[i].peer == peer)
            x = &D->s[i];
    if (!x) {
        if (D->n == DX_SLOTS) {
            if (!D->warned++)
                fprintf(stderr, "qwen35moe cuda: device hand-off: %d copy sites in use; the "
                        "rest go through blocking copies\n", DX_SLOTS);
            return NULL;
        }
        x = &D->s[D->n++];
        x->src_ctx = src_ctx;
        x->dst_ctx = dst_ctx;
        x->dst = dst;
        x->peer = peer;
        if (!(x->done = fc_event_create_ctx(dst_ctx)) ||
            (src_ctx && !(x->ready = fc_event_create_ctx(src_ctx)))) {
            slot_free(x);
            D->n--;
            return NULL;
        }
    }
    if (!peer && x->cap < bytes) {   /* grown once per site in practice: the first pass's size */
        if (x->used)
            fc_event_sync(x->done);
        fc_host_free(x->dst_ctx, x->host);
        x->host = NULL;
        x->cap = 0;
        if (!(x->host = fc_host_alloc(dst_ctx, bytes)))
            return NULL;
        x->cap = bytes;
    }
    return x;
}

int qw_dx_copy(qw_dx *D, fc_cuda_ctx *src_ctx, fc_buffer *src, fc_cuda_ctx *dst_ctx,
               fc_buffer *dst, size_t bytes, int peer)
{
    dx_slot *x = D ? slot_of(D, src_ctx, dst_ctx, dst, bytes, peer != 0) : NULL;
    if (!x)
        return 1;
    if (peer) {
        if (fc_event_record_ctx(dst_ctx, x->done) != 0 || fc_event_wait_ctx(src_ctx, x->done) != 0)
            return -1;
        if (fc_buffer_copy_peer_async(dst, src, bytes, src_ctx) != 0)
            return -1;
        if (fc_event_record_ctx(src_ctx, x->ready) != 0 || dst_wait(dst_ctx, x->ready) != 0)
            return -1;
        x->used = 1;
        return 0;
    }
    if (x->used && fc_event_wait_ctx(src_ctx, x->done) != 0)
        return -1;
    if (fc_buffer_to_cpu_n_async(src, x->host, bytes) != 0 ||
        fc_event_record_ctx(src_ctx, x->ready) != 0 || dst_wait(dst_ctx, x->ready) != 0 ||
        fc_buffer_from_cpu_n_async(dst, x->host, bytes) != 0 ||
        fc_event_record_ctx(dst_ctx, x->done) != 0)
        return -1;
    x->used = 1;
    return 0;
}

int qw_dx_upload(qw_dx *D, fc_cuda_ctx *ctx, fc_buffer *dst, const void *src, size_t bytes)
{
    dx_slot *x = D ? slot_of(D, NULL, ctx, dst, bytes, 0) : NULL;
    if (!x)
        return 1;
    if (x->used && fc_event_sync(x->done) != 0)
        return -1;
    memcpy(x->host, src, bytes);
    if (fc_buffer_from_cpu_n_async(dst, x->host, bytes) != 0 || fc_event_record_ctx(ctx, x->done) != 0)
        return -1;
    x->used = 1;
    return 0;
}

#endif /* USE_CUDA */
