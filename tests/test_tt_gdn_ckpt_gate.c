/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_gdn_ckpt_gate.c — when the multi-turn checkpoint capture may copy
 * (pn_tt_gdn_checkpoint_gate.h), NO CARD.
 *
 * The capture must run while a long prompt's prefill LEND has stopped the decode GDN residency
 * (regions allocated, residency not running): refusing it there left every prompt past the lend
 * threshold without a checkpoint. RED `ckpt_capture_armed_only` (the old rule) must refuse that
 * case. Build with -DPN_TT_GDN_CKPT_GATE_RED to see the lent case fail.
 */
#include "../src/accel/tt/pn_tt_gdn_checkpoint_gate.h"

#include <stdio.h>

static int g_failed, g_run;

static void check(int ok, const char *what)
{
    g_run++;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", what);
    }
}

#ifdef PN_TT_GDN_CKPT_GATE_RED
#define LENT_RED true   /* the old rule, everywhere: the lent case must FAIL */
#else
#define LENT_RED false
#endif

int main(void)
{
    check(pn_tt_gdn_ckpt_capture_allowed(true, false, LENT_RED),
          "lent (regions, residency stopped by prefill LEND): the capture copies");
    check(pn_tt_gdn_ckpt_capture_allowed(true, true, false),
          "armed (regions, residency running): the capture copies");
    check(!pn_tt_gdn_ckpt_capture_allowed(false, false, false),
          "no regions: refused");
    check(!pn_tt_gdn_ckpt_capture_allowed(false, true, false),
          "no regions, even with a running residency: refused");
    check(!pn_tt_gdn_ckpt_capture_allowed(true, false, true),
          "RED ckpt_capture_armed_only: lent is refused (the old rule)");
    check(pn_tt_gdn_ckpt_capture_allowed(true, true, true),
          "RED ckpt_capture_armed_only: armed still copies");
    printf("test_tt_gdn_ckpt_gate: %d checks, %d failed\n", g_run, g_failed);
    return g_failed ? 1 : 0;
}
