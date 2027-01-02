/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file test_tt_issue_census.c
 * @brief The issue census (pn_tt_issue_census.h) over fake accessors, no card:
 *   - every queue region classifies as the dispatch recorder's layout says (head, ring, the
 *     parameter slots and cache, the gate sidecar, polls), and L1 / DRAM outside it as boundary;
 *   - a wrapped accessor passes the call, its bytes and its return code through unchanged;
 *   - accesses book under the step of the NEXT fold, counts and bytes exact; reset zeroes;
 *   - unwrap restores the original functions.
 * Needs USE_TT=1, NOT a card.
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef USE_TT

#include "../src/accel/tt/pn_tt_issue_census.h"
#include "tt/ft_tt_op_l1_layout.h"

static int g_checks, g_failures;
static int g_writes, g_reads;
static uint8_t g_last[64];

static void check(bool ok, const char *what)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s\n", what);
    }
}

static int fake_write(void *user, uint16_t x, uint16_t y, uint64_t addr, const void *src,
                      size_t bytes)
{
    (void)user;
    (void)x;
    (void)y;
    (void)addr;
    g_writes++;
    memcpy(g_last, src, bytes < sizeof(g_last) ? bytes : sizeof(g_last));
    return addr == 0xDEADu ? -7 : 0;
}

static int fake_read(void *user, uint16_t x, uint16_t y, uint64_t addr, void *dst, size_t bytes)
{
    (void)user;
    (void)x;
    (void)y;
    (void)addr;
    g_reads++;
    memset(dst, 0x5A, bytes);
    return 0;
}

int main(void)
{
    const uint64_t q = FT_TT_OP_QUEUE_BASE;
    ft_tt_noc_access noc = { fake_write, fake_read, NULL }, l1 = noc, dram = noc;
    const pn_tt_issue_census_table *t;
    uint32_t words[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, back[8];

    /* classes */
    check(pn_tt_issue_census_class(0, q + 8u, true) == PN_TT_IC_HEAD, "head bump");
    check(pn_tt_issue_census_class(1, q + 0x100u, true) == PN_TT_IC_RING, "ring slot 0");
    check(pn_tt_issue_census_class(1, q + 0x8E0u, true) == PN_TT_IC_RING, "ring slot 63");
    check(pn_tt_issue_census_class(0, q + 0x900u, true) == PN_TT_IC_GATE, "gate entry 0");
    check(pn_tt_issue_census_class(0, q + 0xCF0u, true) == PN_TT_IC_GATE, "gate entry 63");
    check(pn_tt_issue_census_class(1, q + 0x9000u, true) == PN_TT_IC_PARAM, "rotating parameters");
    check(pn_tt_issue_census_class(1, q + 0xA040u, true) == PN_TT_IC_PARAM, "parameter cache");
    check(pn_tt_issue_census_class(1, q + 0x2000u, true) == PN_TT_IC_PARAM, "cache overflow");
    check(pn_tt_issue_census_class(0, q + 0xF000u, true) == PN_TT_IC_QOTHER_W, "group block write");
    check(pn_tt_issue_census_class(0, q + 0x14u, false) == PN_TT_IC_POLL, "completion poll");
    check(pn_tt_issue_census_class(0, q + 0xF000u, false) == PN_TT_IC_QOTHER_R, "group read");
    check(pn_tt_issue_census_class(1, 0x1000u, true) == PN_TT_IC_L1_W, "L1 write");
    check(pn_tt_issue_census_class(1, 0x1000u, false) == PN_TT_IC_L1_R, "L1 read");
    check(pn_tt_issue_census_class(2, q + 8u, true) == PN_TT_IC_DRAM_W, "DRAM write");
    check(pn_tt_issue_census_class(2, 0x40u, false) == PN_TT_IC_DRAM_R, "DRAM read");

    /* wrap: pass-through */
    check(pn_tt_issue_census_wrap(&noc, &l1, &dram) == 0, "wrap");
    check(pn_tt_issue_census_wrap(&noc, &l1, &dram) == -1, "a second wrap refused");
    check(noc.write != fake_write && l1.read != fake_read, "accessors replaced");
    check(l1.write(l1.user, 1, 2, q + 0x100u, words, 32) == 0 && g_writes == 1 &&
              memcmp(g_last, words, 32) == 0, "write passes through");
    check(noc.write(noc.user, 1, 2, 0xDEADu, words, 4) == -7, "return code passes through");
    check(noc.read(noc.user, 1, 2, q + 0x14u, back, 8) == 0 && g_reads == 1 && back[0] == 0x5A5A5A5Au,
          "read passes through");
    pn_tt_issue_census_fold(3);
    check(dram.write(dram.user, 0, 0, 0x40u, words, 16) == 0, "DRAM write");
    check(noc.write(noc.user, 1, 2, q + 8u, words, 4) == 0, "head");
    check(noc.write(noc.user, 1, 2, q + 8u, words, 4) == 0, "head again");
    pn_tt_issue_census_fold(5);
    pn_tt_issue_census_fold(PN_TT_IC_STEPS); /* out of range: ignored, pending kept */
    t = pn_tt_issue_census_table_get();
    check(t->calls[3][PN_TT_IC_RING] == 1 && t->bytes[3][PN_TT_IC_RING] == 32, "ring under step 3");
    check(t->calls[3][PN_TT_IC_L1_W] == 1 && t->bytes[3][PN_TT_IC_L1_W] == 4, "the failed write under step 3");
    check(t->calls[3][PN_TT_IC_POLL] == 1 && t->bytes[3][PN_TT_IC_POLL] == 8, "poll under step 3");
    check(t->calls[5][PN_TT_IC_HEAD] == 2 && t->bytes[5][PN_TT_IC_HEAD] == 8, "two heads under step 5");
    check(t->calls[5][PN_TT_IC_DRAM_W] == 1 && t->calls[3][PN_TT_IC_DRAM_W] == 0, "DRAM under step 5 only");
    check(t->seconds[3][PN_TT_IC_RING] >= 0.0 && t->seconds[5][PN_TT_IC_HEAD] >= 0.0, "seconds booked");
    {
        uint64_t n = 0;

        for (unsigned s = 0; s < PN_TT_IC_STEPS; s++)
            for (unsigned c = 0; c < PN_TT_IC_CLASSES; c++)
                n += t->calls[s][c];
        check(n == 6, "every access booked once");
    }
    pn_tt_issue_census_reset();
    check(t->calls[5][PN_TT_IC_HEAD] == 0 && t->calls[3][PN_TT_IC_RING] == 0, "reset zeroes");
    pn_tt_issue_census_unwrap();
    check(noc.write == fake_write && l1.read == fake_read && dram.write == fake_write, "unwrap restores");

    printf("test_tt_issue_census: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

#else
int main(void)
{
    printf("test_tt_issue_census: needs USE_TT=1 (skipped)\n");
    return 0;
}
#endif
