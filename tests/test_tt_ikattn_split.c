/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file test_tt_ikattn_split.c
 * @brief The split attention's member plan (pn_tt_ikattn_member_plan, PN_IK_TT_ATTN_SPLIT), no card. For Inkling's
 *   shape (8 KV groups of 3 Q heads) and others, every split 1 .. heads a group:
 *   - every Q head is served by exactly one member, and that member's group is the head's KV group;
 *   - every member has at least one head, its heads are consecutive, and no member spans two groups;
 *   - every member has its own history ring (distinct, < members);
 *   - members 0 .. kv_heads - 1 are the unsplit arm's groups 0 .. kv_heads - 1 (their cores stay 50-57);
 *   - split 0, split > heads a group and a member out of range are refused;
 *   - the roles (pn_tt_ikattn_member_role): at split 3 with roles each group has one K, one V and one Q member (parts
 *     0, 2, 1), every other split or roles off ROLE_ALL.
 * RED: PN_TT_RED=ikattn_split_heads (every part takes its group's first heads), PN_TT_RED=ikattn_ring_shared (a
 * group's members share one ring) and PN_TT_RED=ikattn_roles_nov (part 2 a second Q member) must each fail. Needs
 * USE_TT=1, NOT a card.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef USE_TT

#include "../src/accel/tt/pn_tt_ikattn.h"
#include "tt/ft_tt_op_ikattn.h"

#define MAX_HEADS 64u
#define MAX_MEMBERS 32u

static int g_checks, g_failures;

static void check(bool ok, const char *what, uint32_t q_rows, uint32_t kv, uint32_t split)
{
    g_checks++;
    if (!ok) {
        g_failures++;
        printf("FAIL %s (q_rows %u, kv_heads %u, split %u)\n", what, q_rows, kv, split);
    }
}

static void check_shape(uint32_t q_rows, uint32_t kv)
{
    for (uint32_t split = 1; split <= q_rows && kv * split <= MAX_MEMBERS; split++) {
        uint32_t served[MAX_HEADS], rings[MAX_MEMBERS];
        bool heads_ok = true, group_ok = true, ring_ok = true, first_ok = true;
        pn_tt_ikattn_member p;

        memset(served, 0, sizeof(served));
        memset(rings, 0, sizeof(rings));
        for (uint32_t m = 0; m < kv * split; m++) {
            if (pn_tt_ikattn_member_plan(q_rows, kv, split, m, &p) != 0) {
                check(false, "a member in range is refused", q_rows, kv, split);
                continue;
            }
            heads_ok = heads_ok && p.q_rows >= 1u && p.q_first + p.q_rows <= q_rows * kv;
            group_ok = group_ok && p.group < kv && p.q_first / q_rows == p.group &&
                       (p.q_first + p.q_rows - 1u) / q_rows == p.group;
            ring_ok = ring_ok && p.ring < kv * split && rings[p.ring]++ == 0u;
            if (m < kv)
                first_ok = first_ok && p.group == m && (split > 1u || (p.q_first == m * q_rows && p.q_rows == q_rows));
            for (uint32_t h = p.q_first; h < p.q_first + p.q_rows && h < MAX_HEADS; h++)
                served[h]++;
        }
        for (uint32_t h = 0; h < q_rows * kv; h++)
            heads_ok = heads_ok && served[h] == 1u;
        check(heads_ok, "every head served exactly once", q_rows, kv, split);
        check(group_ok, "a member's heads are its group's", q_rows, kv, split);
        check(ring_ok, "every member has its own ring", q_rows, kv, split);
        check(first_ok, "members 0 .. kv_heads - 1 are groups 0 .. kv_heads - 1", q_rows, kv, split);
    }
    {
        pn_tt_ikattn_member p;

        check(pn_tt_ikattn_member_plan(q_rows, kv, 0u, 0u, &p) != 0, "split 0 refused", q_rows, kv, 0u);
        check(pn_tt_ikattn_member_plan(q_rows, kv, q_rows + 1u, 0u, &p) != 0, "split > heads refused", q_rows, kv,
              q_rows + 1u);
        check(pn_tt_ikattn_member_plan(q_rows, kv, 1u, kv, &p) != 0, "member out of range refused", q_rows, kv, 1u);
    }
}

static void check_roles(void)
{
    uint32_t seen[4] = {0u, 0u, 0u, 0u};

    for (uint32_t part = 0; part < 3u; part++) {
        const uint32_t role = pn_tt_ikattn_member_role(3u, part, 1);

        if (role < 4u)
            seen[role]++;
    }
    check(seen[FT_TT_OP_IKATTN_ROLE_K] == 1u && seen[FT_TT_OP_IKATTN_ROLE_V] == 1u &&
              seen[FT_TT_OP_IKATTN_ROLE_Q] == 1u && seen[FT_TT_OP_IKATTN_ROLE_ALL] == 0u,
          "roles at split 3: one K, one V, one Q member a group", 3u, 8u, 3u);
    check(pn_tt_ikattn_member_role(3u, 0u, 1) == FT_TT_OP_IKATTN_ROLE_K, "part 0 (members 0-7, member 0 joins) is K",
          3u, 8u, 3u);
    check(pn_tt_ikattn_member_role(3u, 1u, 0) == FT_TT_OP_IKATTN_ROLE_ALL, "roles off: ROLE_ALL", 3u, 8u, 3u);
    for (uint32_t split = 1; split <= 4u; split++)
        if (split != 3u)
            for (uint32_t part = 0; part < split; part++)
                check(pn_tt_ikattn_member_role(split, part, 1) == FT_TT_OP_IKATTN_ROLE_ALL,
                      "roles at a split other than 3: ROLE_ALL", 3u, 8u, split);
}

int main(void)
{
    check_roles();
    check_shape(3u, 8u); /* Inkling 2: 24 Q / 8 KV */
    check_shape(4u, 8u);
    check_shape(2u, 4u);
    check_shape(1u, 16u);
    check_shape(8u, 4u);
    printf("test_tt_ikattn_split: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

#else

int main(void)
{
    printf("test_tt_ikattn_split: needs USE_TT=1 (skipped)\n");
    return 0;
}

#endif
