/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file tp_head_split_flags.h
 * @brief Parsing of QWEN35_TP_HEAD_SPLIT and QWEN35_TP_HEAD_SPLIT_MAX_N.
 *
 * Pure functions of the env string so the defaults are testable without a GPU.
 * Default ON (cap 3 rows); `QWEN35_TP_HEAD_SPLIT=0` turns the split off.
 *
 * @status stable
 * @issues none
 * @todo none
 */
#ifndef PN_TP_HEAD_SPLIT_FLAGS_H
#define PN_TP_HEAD_SPLIT_FLAGS_H

#include <stdlib.h>

#define PN_TP_HEAD_SPLIT_DEFAULT_MAX_N 3

/* Unset or empty = on; only a leading '0' turns it off. */
static inline int pn_tp_head_split_parse_on(const char *env)
{
    return !(env && env[0] == '0');
}

/* Unset or empty = 3; floor 1. */
static inline int pn_tp_head_split_parse_max_n(const char *env)
{
    int v = env && env[0] ? atoi(env) : PN_TP_HEAD_SPLIT_DEFAULT_MAX_N;
    return v < 1 ? 1 : v;
}

#endif
