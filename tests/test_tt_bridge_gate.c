/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_bridge_gate.c
 * @brief The hand-off gate (pn_tt_residency_gate_next), no card. A FAKE CARD whose consumer
 *   core honours the S2 sidecar the way resident_precondition.h does (ftq_pre_parse /
 *   ftq_pre_compare on the producer's control words 4..7) and whose producer runs only when the
 *   test lets it, so "the consumer waited on the card" is observable:
 *   - the entry {index, producer xy | tag, producer's issued count, producer's nonce} lands at
 *     control + 0x900 + 16 * (index & mask), written BEFORE the consumer's head;
 *   - a gated descriptor does not run while its producer is short, and runs once it completes;
 *   - the gate is one-shot (the next descriptor runs at once);
 *   - the join (ikattn's gated run): member 0's descriptor, then a cached NOP gated on each other member, so
 *     member 0's count proves them all;
 *   - refusals: no producer work, a coordinate past six bits, the producer itself.
 *   The RED child (`PN_TT_RED=bridge_gate_stale`, its own process: the knob is read once)
 *   writes the entry under the next index and must FAIL.
 * Needs USE_TT=1, NOT a card.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_TT

#include "../src/accel/tt/pn_tt_device_internal.h"
#include "tt/ft_tt_op_l1_layout.h"
#include "tt/kernels/resident_precondition_protocol.h"

#define CORES 4u
#define QUEUE_WORDS (0x10000u / 4u)
#define RING_SLOTS 16u
#define LOG_MAX 256u

static int g_checks, g_failures;

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

/* ================================================================
 * The fake card
 * ================================================================ */

static uint32_t g_l1[CORES][QUEUE_WORDS];
static uint16_t g_x[CORES], g_y[CORES];
static uint32_t g_cores;
static bool g_hold[CORES];       /* a held core runs nothing (a producer still working) */
static uint32_t g_log_core[LOG_MAX], g_log_offset[LOG_MAX], g_log_n;

static int fake_core(uint16_t x, uint16_t y)
{
    for (uint32_t c = 0; c < g_cores; c++)
        if (g_x[c] == x && g_y[c] == y)
            return (int)c;
    return -1;
}

/** Run core `c`'s published descriptors in order, each after its sidecar precondition holds. */
static void fake_run(int c)
{
    uint32_t *control = g_l1[c];

    if (g_hold[c])
        return;
    while (control[FT_TT_QUEUE_FIELD_COMPLETED_COUNT] < control[FT_TT_QUEUE_FIELD_HEAD]) {
        const uint32_t index = control[FT_TT_QUEUE_FIELD_COMPLETED_COUNT];
        const uint32_t mask = control[1] - 1u;
        const uint32_t *d = &control[(0x100u + (index & mask) * 32u) / 4u];
        const uint32_t *entry = &control[ftq_pre_entry_offset(index, mask) / 4u];
        ftq_pre_entry pre;
        const uint32_t verdict = ftq_pre_parse(entry, index, &pre);

        if (verdict == (uint32_t)kPreMalformed) {
            control[FT_TT_QUEUE_FIELD_ERROR] = 7u; /* kErrBadParameters */
            return;
        }
        if (verdict == (uint32_t)kPreValid) {
            const int p = fake_core((uint16_t)pre.x, (uint16_t)pre.y);

            if (p < 0 || ftq_pre_compare(&pre, &g_l1[p][4]) != (uint32_t)kPreMet)
                return; /* the reader spins: the descriptor stays unconsumed */
        }
        control[FT_TT_QUEUE_FIELD_COMPLETED_TOKEN] = d[1];
        control[FT_TT_QUEUE_FIELD_STATE] = FT_TT_QUEUE_STATE_IDLE;
        control[FT_TT_QUEUE_FIELD_COMPLETED_COUNT] = index + 1u;
    }
}

static int fake_write(void *user, uint16_t x, uint16_t y, uint64_t address, const void *src,
                      size_t bytes)
{
    const int c = fake_core(x, y);
    const uint64_t offset = address - FT_TT_OP_QUEUE_BASE;

    (void)user;
    if (c < 0 || address < FT_TT_OP_QUEUE_BASE || offset + bytes > 0x10000u)
        return FT_TT_OK; /* DRAM and the rest of L1 are not modelled */
    if (g_log_n < LOG_MAX) {
        g_log_core[g_log_n] = (uint32_t)c;
        g_log_offset[g_log_n++] = (uint32_t)offset;
    }
    memcpy((uint8_t *)g_l1[c] + offset, src, bytes);
    return FT_TT_OK;
}

static int fake_read(void *user, uint16_t x, uint16_t y, uint64_t address, void *dst,
                     size_t bytes)
{
    const int c = fake_core(x, y);
    const uint64_t offset = address - FT_TT_OP_QUEUE_BASE;

    (void)user;
    if (c < 0 || address < FT_TT_OP_QUEUE_BASE || offset + bytes > 0x10000u)
        return FT_TT_ERROR;
    memcpy(dst, (const uint8_t *)g_l1[c] + offset, bytes);
    return FT_TT_OK;
}

static pn_tt_device *fake_device(void)
{
    pn_tt_device *d = calloc(1, sizeof(*d));

    if (!d)
        return NULL;
    d->runtime.noc.write = fake_write;
    d->runtime.noc.read = fake_read;
    d->runtime.bulk_l1.write = fake_write;
    d->runtime.bulk_l1.read = fake_read;
    memset(g_l1, 0, sizeof(g_l1));
    memset(g_hold, 0, sizeof(g_hold));
    g_cores = 0u;
    g_log_n = 0u;
    return d;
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
    if (ft_tt_queue_init(&d->runtime.noc, r->core_x, r->core_y, FT_TT_OP_QUEUE_BASE, RING_SLOTS,
                         0x1234u + c, &r->queue) != FT_TT_OK)
        return;
    r->running = true;
    r->processor_mask = PN_TT_ONCARD_TRIAD_MASK;
    r->last_alive_seconds = pn_tt_now_seconds();
    r->await_shape = PN_TT_AWAIT_LINE;
    r->issue_shape = PN_TT_ISSUE_WORD;
}

static int issue(pn_tt_residency *r)
{
    uint32_t words[FT_TT_QUEUE_PARAM_WORDS];

    memset(words, 0, sizeof(words));
    words[0] = 0x51u;
    return pn_tt_residency_enqueue(r, FT_TT_QUEUE_OP_ATTENTION, words, 1u);
}

static uint32_t completed(int c)
{
    fake_run(c);
    return g_l1[c][FT_TT_QUEUE_FIELD_COMPLETED_COUNT];
}

/* ================================================================
 * The checks
 * ================================================================ */

/** The hand-off: the entry's words and place, before the head; the wait; one-shot. */
static void test_hand_off(void)
{
    pn_tt_device *d = fake_device();
    pn_tt_residency producer, consumer;
    uint32_t entry_at = LOG_MAX, head_at = LOG_MAX, index, off;

    if (!d)
        return;
    fake_arm(d, &producer, "ikres", 5u);
    fake_arm(d, &consumer, "reduce", 7u);
    /* earlier work on the consumer, so the gated descriptor is not slot 0 */
    check(issue(&consumer) == 0 && completed(1) == 1u, "an ungated descriptor runs at once");
    g_hold[0] = true;
    check(issue(&producer) == 0 && issue(&producer) == 0, "the producer's two descriptors issue");
    check(pn_tt_residency_gate_next(&consumer, &producer) == 0, "the gate is recorded");
    index = consumer.queue.issued;
    g_log_n = 0u;
    check(issue(&consumer) == 0, "the gated descriptor issues");
    off = ftq_pre_entry_offset(index, RING_SLOTS - 1u);
    for (uint32_t i = 0; i < g_log_n; i++) {
        if (g_log_core[i] == 1u && g_log_offset[i] == off && entry_at == LOG_MAX)
            entry_at = i;
        if (g_log_core[i] == 1u && g_log_offset[i] == FT_TT_QUEUE_FIELD_HEAD * 4u)
            head_at = i;
    }
    check(entry_at < head_at && head_at != LOG_MAX, "the entry is written before the consumer's head");
    {
        const uint32_t *e = &g_l1[1][off / 4u];

        check(e[kPreWordIndex] == index, "entry word 0: the descriptor's own index");
        check(e[kPreWordXy] == ftq_pre_xy_word(5u, 2u), "entry word 1: the producer's xy and the tag");
        check(e[kPreWordCount] == 2u, "entry word 2: the producer's issued count");
        check(e[kPreWordNonce] == producer.queue.run_nonce, "entry word 3: the producer's nonce");
    }
    check(completed(1) == 1u, "the gated descriptor waits while the producer is short");
    g_hold[0] = false;
    check(completed(0) == 2u, "the producer completes");
    check(completed(1) == 2u, "the gated descriptor runs once the producer completed");
    /* one-shot: with the producer held again behind new work, the next descriptor does not wait */
    g_hold[0] = true;
    check(issue(&producer) == 0, "the producer's third descriptor issues");
    check(issue(&consumer) == 0 && completed(1) == 3u, "the gate is one-shot: the next descriptor runs at once");
    free(d);
}

/** The join, as ikattn's gated run builds it: member 0's own descriptor gated on the producer, then a cached NOP
 *  gated on each other member (pn_tt_residency_gate_queue + pn_tt_residency_enqueue_cached), so member 0's count
 *  reaches its last only after every member and the producer completed. */
static void test_join(void)
{
    pn_tt_device *d = fake_device();
    pn_tt_residency producer, m[3];

    if (!d)
        return;
    fake_arm(d, &producer, "dense0", 5u);
    fake_arm(d, &m[0], "ikattn0", 7u);
    fake_arm(d, &m[1], "ikattn1", 8u);
    fake_arm(d, &m[2], "ikattn2", 9u);
    g_hold[0] = g_hold[2] = g_hold[3] = true; /* the producer and members 1, 2 still working */
    check(issue(&producer) == 0, "the producer issues");
    for (int g = 0; g < 3; g++)
        check(pn_tt_residency_gate_queue(&m[g], &producer.queue) == 0 && issue(&m[g]) == 0,
              "each member's descriptor issues gated on the producer");
    for (int g = 1; g < 3; g++)
        check(pn_tt_residency_gate_queue(&m[0], &m[g].queue) == 0 &&
                  pn_tt_residency_enqueue_cached(&m[0], FT_TT_QUEUE_OP_NOP, m[0].queue.control_address, 0u, 0u,
                                                 0u, 0u, 0u) == 0,
              "member 0's NOP issues gated on the other member");
    check(completed(1) == 0u, "the join: nothing on member 0 runs while the producer is short");
    g_hold[0] = false;
    check(completed(0) == 1u && completed(1) == 1u, "member 0's own descriptor runs once the producer completed");
    g_hold[2] = false;
    check(completed(2) == 1u && completed(1) == 2u, "member 0 passes member 1's NOP once member 1 completed");
    check(completed(1) == 2u, "and waits at member 2's NOP while member 2 is short");
    g_hold[3] = false;
    check(completed(3) == 1u && completed(1) == 3u, "member 0's count proves every member once member 2 completed");
    free(d);
}

/** What the gate refuses, recording nothing. */
static void test_refusals(void)
{
    pn_tt_device *d = fake_device();
    pn_tt_residency producer, consumer, far;

    if (!d)
        return;
    fake_arm(d, &producer, "ikres", 5u);
    fake_arm(d, &consumer, "reduce", 7u);
    fake_arm(d, &far, "far", 70u);
    check(pn_tt_residency_gate_next(&consumer, &producer) != 0 && !consumer.gate_set,
          "refused: the producer has nothing issued");
    check(issue(&producer) == 0 && issue(&far) == 0, "the producers issue");
    check(pn_tt_residency_gate_next(&producer, &producer) != 0, "refused: the producer itself");
    check(pn_tt_residency_gate_next(&consumer, &far) != 0 && !consumer.gate_set,
          "refused: a coordinate past the sidecar's six bits");
    producer.running = false;
    check(pn_tt_residency_gate_next(&consumer, &producer) != 0, "refused: the producer is not running");
    free(d);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--red-child") == 0) {
        test_hand_off();
        test_join();
        printf("test_tt_bridge_gate (red child): %d checks, %d failed\n", g_checks, g_failures);
        return g_failures ? 1 : 0;
    }
    test_hand_off();
    test_join();
    test_refusals();
    {
        char command[1024];
        int rc;

        snprintf(command, sizeof(command),
                 "PN_TT_RED=bridge_gate_stale %s --red-child > /dev/null 2>&1", argv[0]);
        rc = system(command);
        check(rc != 0, "the RED child (bridge_gate_stale) FAILS the hand-off checks");
    }
    printf("test_tt_bridge_gate: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

#else

int main(void)
{
    printf("test_tt_bridge_gate: skipped (USE_TT=0)\n");
    return 0;
}

#endif
