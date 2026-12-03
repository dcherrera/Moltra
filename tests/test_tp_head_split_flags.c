/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tp_head_split_flags.c
 * @brief TP head split ships on, cap 3 rows; `=0` turns it off.
 *
 * @status stable
 * @issues none
 * @todo none
 */
#include "../src/accel/tp_head_split_flags.h"

#include <stdio.h>

static int g_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_failed++; \
    } \
} while (0)

int main(void)
{
    CHECK(pn_tp_head_split_parse_on(NULL) == 1, "unset = on");
    CHECK(pn_tp_head_split_parse_on("") == 1, "empty = on");
    CHECK(pn_tp_head_split_parse_on("1") == 1, "=1 = on");
    CHECK(pn_tp_head_split_parse_on("0") == 0, "=0 = off");

    CHECK(pn_tp_head_split_parse_max_n(NULL) == 3, "cap default 3");
    CHECK(pn_tp_head_split_parse_max_n("") == 3, "empty cap = 3");
    CHECK(pn_tp_head_split_parse_max_n("2") == 2, "cap 2");
    CHECK(pn_tp_head_split_parse_max_n("0") == 1, "cap floor 1");
    CHECK(pn_tp_head_split_parse_max_n("-5") == 1, "negative cap floor 1");

    if (g_failed) {
        fprintf(stderr, "test_tp_head_split_flags: %d FAILED\n", g_failed);
        return 1;
    }
    printf("test_tp_head_split_flags: ok\n");
    return 0;
}
