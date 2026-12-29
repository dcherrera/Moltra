/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file host_signals_fixed_stub.c
 * @brief Fixed host memory in place of src/core/mem/pn_host_signals.c, for tests that run the
 *        memory watcher and must not depend on the machine they run on: 64 GiB total,
 *        48 GiB available, no PSI, no cgroup. A loaded test box (low MemAvailable, WATCH)
 *        would otherwise clamp the admitted window and fail a check about the ctx cap.
 *        `-DPN_HOST_SIGNALS_STUB_TIGHT` reports 1 GiB available instead (the red proof).
 *
 * @status Used by test_context_budget.
 * @issues None
 * @todo None
 */

#include "../src/core/mem/pn_host_signals.h"

#include <string.h>

#define STUB_TOTAL_BYTES (64ULL << 30)
#ifdef PN_HOST_SIGNALS_STUB_TIGHT
#define STUB_AVAIL_BYTES (1ULL << 30)
#else
#define STUB_AVAIL_BYTES (48ULL << 30)
#endif

void pn_host_signals_sample(pn_host_sample *out)
{
    memset(out, 0, sizeof(*out));
    out->total_bytes = STUB_TOTAL_BYTES;
    out->avail_bytes = STUB_AVAIL_BYTES;
}

bool pn_read_proc_meminfo(uint64_t *total_bytes, uint64_t *avail_bytes)
{
    *total_bytes = STUB_TOTAL_BYTES;
    *avail_bytes = STUB_AVAIL_BYTES;
    return true;
}

void pn_read_portable_memory(uint64_t *total_bytes, uint64_t *avail_bytes)
{
    *total_bytes = STUB_TOTAL_BYTES;
    *avail_bytes = STUB_AVAIL_BYTES;
}

bool pn_read_proc_pressure(double *some_avg10, double *full_avg10)
{
    *some_avg10 = 0.0;
    *full_avg10 = 0.0;
    return false;
}

bool pn_read_cgroup_v2_memory(uint64_t *current, uint64_t *high, uint64_t *max)
{
    *current = 0;
    *high = 0;
    *max = 0;
    return false;
}
