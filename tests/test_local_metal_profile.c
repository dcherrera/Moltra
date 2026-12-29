/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_local_metal_profile.c
 * @brief  The placement Moltra Local gives a catalog profile (pn_local_profile_placement): a mac-metal-* profile on
 *         the mac-cpu unit asks for Metal (and stays CPU-only for any card), a mac-cpu-* profile and a card profile do
 *         not. Without this a mac-metal-bf16 catalog load runs on the CPU and nothing says so.
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <string.h>

#include "../src/local/local_load.h"

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

static void expect(const char *profile, const char *unit, int cpu_only, int metal)
{
    int c = -1, m = -1;
    char what[160];
    pn_local_profile_placement(profile, unit, &c, &m);
    snprintf(what, sizeof what, "%s on %s: cpu_only %d, metal %d", profile ? profile : "(none)", unit, cpu_only, metal);
    check(c == cpu_only && m == metal, what);
}

int main(void)
{
    printf("test_local_metal_profile\n");
    expect("mac-metal-bf16", "mac-cpu", 1, 1);
    expect("mac-cpu-bf16", "mac-cpu", 1, 0);
    expect("cpu", "cpu", 1, 0);
    expect("k80-bf16", "k80-gpu", 0, 0);
    expect(NULL, "mac-cpu", 1, 0);
    printf(g_failed ? "test_local_metal_profile: FAILED\n" : "test_local_metal_profile: all passed\n");
    return g_failed;
}
