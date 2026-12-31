/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_eltwise_join.c
 * @brief The MoE bridge's K-producer join (pn_tt_eltwise_group_gate_next), no card. A fake card
 *   (test_tt_bridge_gate.c's: the queue region of each core in host memory, nothing run) under an
 *   eltwise set of three members:
 *   - one member used: member 0 gated on the producer, the next descriptor deferred;
 *   - a split that goes out PULLED: every used member gated (each one's next enqueue writes the
 *     producer's entry), so a consumer waiting on member 0 waits on the set;
 *   - a split that would go out unpulled (PN_TT_GROUP_PULL=0): nothing gated, 0 returned;
 *   - a member not running, the producer not running, or a member due to idle-retire (left running: only
 *     the submit retires): nothing gated, -1;
 *   - pn_tt_eltwise_group_pending_vouched: false with nothing pending.
 * Needs USE_TT=1, NOT a card.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_TT

#include "../src/accel/tt/pn_tt_device_internal.h"
#include "../src/accel/tt/pn_tt_eltwise_group.h"
#include "tt/ft_tt_op_l1_layout.h"

#define CORES 4u
#define QUEUE_WORDS (0x10000u / 4u)
#define RING_SLOTS 16u

static int g_checks, g_failures;

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

static uint32_t g_l1[CORES][QUEUE_WORDS];
static uint16_t g_x[CORES], g_y[CORES];
static uint32_t g_cores;

static int fake_core(uint16_t x, uint16_t y)
{
    for (uint32_t c = 0; c < g_cores; c++)
        if (g_x[c] == x && g_y[c] == y)
            return (int)c;
    return -1;
}

static int fake_write(void *user, uint16_t x, uint16_t y, uint64_t address, const void *src, size_t bytes)
{
    const int c = fake_core(x, y);
    const uint64_t offset = address - FT_TT_OP_QUEUE_BASE;

    (void)user;
    if (c < 0 || address < FT_TT_OP_QUEUE_BASE || offset + bytes > 0x10000u)
        return FT_TT_OK; /* DRAM and the rest of L1 are not modelled */
    memcpy((uint8_t *)g_l1[c] + offset, src, bytes);
    return FT_TT_OK;
}

static int fake_read(void *user, uint16_t x, uint16_t y, uint64_t address, void *dst, size_t bytes)
{
    const int c = fake_core(x, y);
    const uint64_t offset = address - FT_TT_OP_QUEUE_BASE;

    (void)user;
    if (c < 0 || address < FT_TT_OP_QUEUE_BASE || offset + bytes > 0x10000u)
        return FT_TT_ERROR;
    memcpy(dst, (const uint8_t *)g_l1[c] + offset, bytes);
    return FT_TT_OK;
}

static void fake_arm(pn_tt_device *d, pn_tt_residency *r, const char *name, uint16_t x)
{
    const uint32_t c = g_cores++;

    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%s", name);
    r->runtime = &d->runtime;
    r->core_index = 100u + c;
    r->core_x = x;
    r->core_y = 2u;
    g_x[c] = r->core_x;
    g_y[c] = r->core_y;
    if (ft_tt_queue_init(&d->runtime.noc, r->core_x, r->core_y, FT_TT_OP_QUEUE_BASE, RING_SLOTS, 0x1234u + c,
                         &r->queue) != FT_TT_OK)
        return;
    r->running = true;
    r->processor_mask = PN_TT_ONCARD_TRIAD_MASK;
    r->last_alive_seconds = pn_tt_now_seconds();
    r->await_shape = PN_TT_AWAIT_LINE;
    r->issue_shape = PN_TT_ISSUE_WORD;
}

/** A device whose eltwise set is three decode members, and a producer (the MoE member 0). */
static pn_tt_device *fake_device(pn_tt_residency *producer)
{
    pn_tt_device *d = calloc(1, sizeof(*d));

    if (!d)
        return NULL;
    d->runtime.noc.write = fake_write;
    d->runtime.noc.read = fake_read;
    d->runtime.bulk_l1.write = fake_write;
    d->runtime.bulk_l1.read = fake_read;
    memset(g_l1, 0, sizeof(g_l1));
    g_cores = 0u;
    d->single_row = true;
    fake_arm(d, &d->eltwise, "eltwise", 1u);
    fake_arm(d, &d->eltwise_member[0], "eltwise1", 2u);
    fake_arm(d, &d->eltwise_member[1], "eltwise2", 3u);
    d->eltwise_members = 3u;
    d->eltwise_decode_members = 3u;
    fake_arm(d, producer, "moe0", 4u);
    producer->queue.issued = 5u; /* the producer's work so far: the count every gate names */
    return d;
}

static uint32_t gated(pn_tt_device *d)
{
    return (uint32_t)d->eltwise.gate_set + d->eltwise_member[0].gate_set + d->eltwise_member[1].gate_set;
}

static void test_split_pulled(void)
{
    pn_tt_residency producer;
    pn_tt_device *d = fake_device(&producer);

    check(d && pn_tt_eltwise_group_members_used(d, 6u, FT_TT_OP_VECTOR_FN_MUL) == 3u,
          "setup: a 6-tile MUL splits over the three members");
    check(pn_tt_eltwise_group_gate_next(d, 6u, FT_TT_OP_VECTOR_FN_MUL, &producer) == 3, "pulled split: 3 gated");
    check(gated(d) == 3u, "pulled split: every member's next descriptor is gated");
    check(d->eltwise.gate[1] == 5u && d->eltwise_member[1].gate[1] == 5u,
          "pulled split: each gate names the producer's issued count");
    check(d->eltwise_defer_next && d->eltwise_gated == 3u, "pulled split: the descriptor deferred, the set recorded");
    check(!pn_tt_eltwise_group_pending_vouched(d), "nothing pending: not vouched");
    free(d);
}

static void test_one_member(void)
{
    pn_tt_residency producer;
    pn_tt_device *d = fake_device(&producer);

    /* 5 tiles do not divide over 3: the submit runs it whole on member 0 */
    check(pn_tt_eltwise_group_gate_next(d, 5u, FT_TT_OP_VECTOR_FN_MUL, &producer) == 1, "one member: 1 gated");
    check(d->eltwise.gate_set && gated(d) == 1u, "one member: member 0 alone is gated");
    free(d);
}

static void test_refusals(void)
{
    pn_tt_residency producer;
    pn_tt_device *d = fake_device(&producer);

    d->eltwise_member[1].running = false;
    check(pn_tt_eltwise_group_gate_next(d, 6u, FT_TT_OP_VECTOR_FN_MUL, &producer) == -1 && gated(d) == 0u &&
              !d->eltwise_defer_next,
          "refused: a member not running gates nothing");
    d->eltwise_member[1].running = true;
    /* idle past the retire limit (5 s): refused, and NOT retired here (pn_tt_eltwise refuses
     * outright once member 0 is stopped; only the submit retires and re-arms) */
    d->eltwise.last_alive_seconds = pn_tt_now_seconds() - 60.0;
    check(pn_tt_eltwise_group_gate_next(d, 6u, FT_TT_OP_VECTOR_FN_MUL, &producer) == -1 && gated(d) == 0u,
          "refused: member 0 is due to idle-retire");
    check(d->eltwise.running, "member 0 is left running for the submit to retire");
    d->eltwise.last_alive_seconds = pn_tt_now_seconds();
    producer.running = false;
    check(pn_tt_eltwise_group_gate_next(d, 6u, FT_TT_OP_VECTOR_FN_MUL, &producer) == -1 && gated(d) == 0u,
          "refused: the producer is not running");
    free(d);
}

/** Its own process state: the group pull's knob is read once a pull struct, so a fresh device. */
static void test_split_unpulled(void)
{
    pn_tt_residency producer;
    pn_tt_device *d;

    setenv("PN_TT_GROUP_PULL", "0", 1);
    d = fake_device(&producer);
    check(pn_tt_eltwise_group_gate_next(d, 6u, FT_TT_OP_VECTOR_FN_MUL, &producer) == 0 && gated(d) == 0u &&
              !d->eltwise_defer_next,
          "unpulled split: nothing gated, 0 (member 0's count would not cover the set)");
    unsetenv("PN_TT_GROUP_PULL");
    free(d);
}

int main(void)
{
    test_split_pulled();
    test_one_member();
    test_refusals();
    test_split_unpulled();
    printf("test_tt_eltwise_join: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

#else

int main(void)
{
    printf("test_tt_eltwise_join: skipped (USE_TT=0)\n");
    return 0;
}

#endif
