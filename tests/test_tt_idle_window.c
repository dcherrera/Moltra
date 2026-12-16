/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_idle_window.c — the IDLE CLOCK window arithmetic, NO CARD and NO USE_TT.
 *
 * The negative family busies the clock printed (render -5.54, head-norm -4.26, gdn -11.33
 * ms/token) came from three edges the old arithmetic folded into one subtraction:
 *   1. a wait in flight at the start snapshot is credited in full inside the window;
 *   2. a family not running at the start had a zero start word (idle since launch);
 *   3. nothing bounded busy to [0, window].
 * Each edge is reproduced here and must be NAMED (flag / verdict) and CLIPPED, and the old
 * arithmetic is run beside it to show it really produced the negative number.
 */

#include "../src/accel/tt/pn_tt_idle_window.h"

#include <stdio.h>

static int g_failed = 0;
static int g_checked = 0;

#define CHECK(cond, msg) do { \
    g_checked++; \
    if (!(cond)) { \
        g_failed++; \
        printf("  FAIL %s\n", (msg)); \
    } \
} while (0)

#define UNIT (16.0 / 1.35e9)

static bool near(double got, double want, double tolerance)
{
    double d = got - want;

    return (d < 0.0 ? -d : d) <= tolerance;
}

static pn_tt_idle_sample sample(uint32_t word, bool running, bool waiting)
{
    pn_tt_idle_sample s = { true, running, true, waiting, word };

    return s;
}

/** The arithmetic the clock used before the idle window. */
static double old_busy(uint32_t start, uint32_t end, double window, double tokens)
{
    return (window - (double)(uint32_t)(end - start) * UNIT) / tokens;
}

int main(void)
{
    const double window = 10.0, tokens = 100.0;
    const uint32_t s0 = 1000u;
    /* 4 s of idle inside a 10 s window: busy 6 s over 100 tokens = 60 ms */
    const uint32_t four_s = (uint32_t)(4.0 / UNIT);
    pn_tt_idle_window_result r;
    pn_tt_idle_sample a, b;

    printf("idle window: the ordinary case\n");
    a = sample(s0, true, false);
    b = sample(s0 + four_s, true, false);
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_OK, "verdict OK");
    CHECK(near(r.busy_per_token, 0.06, 1e-6), "busy = (window - idle) / tokens");
    CHECK(pn_tt_idle_window_flags(&r)[0] == '\0', "no flags");

    printf("idle window: a wait spanning the start (render, head-norm)\n");
    /* 13 s credited: the family's wait began 3 s before the snapshot and ended inside it */
    a = sample(s0, true, true);
    b = sample(s0 + (uint32_t)(13.0 / UNIT), true, false);
    CHECK(old_busy(a.word, b.word, window, tokens) < 0.0,
          "the old arithmetic read this window NEGATIVE (the -5.54 ms class)");
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_OK && r.spans_start && r.clipped,
          "flagged: spans the start, clipped");
    CHECK(r.busy_per_token == 0.0, "busy clipped to 0, never negative");
    CHECK(near(r.idle_seconds, 13.0, 1e-6), "the raw idle is kept for the print");
    CHECK(pn_tt_idle_window_flags(&r)[0] == '<', "flag '<' (busy is a lower bound)");

    printf("idle window: a wait spanning the end\n");
    a = sample(s0, true, false);
    b = sample(s0 + four_s, true, true);
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.spans_end && !r.spans_start && !r.clipped, "flagged: spans the end only");
    CHECK(pn_tt_idle_window_flags(&r)[0] == '>', "flag '>' (busy is an upper bound)");

    printf("idle window: not running at the start\n");
    a = sample(0u, false, false);
    b = sample(s0 + four_s, true, false);
    CHECK(old_busy(0u, b.word, window, tokens) < old_busy(s0, b.word, window, tokens),
          "the old zero start word booked all idle since launch");
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_NOT_RUNNING_AT_START, "excluded, not booked");

    printf("idle window: no clock / unread / unknown status\n");
    a = sample(s0, true, false);
    b = sample(s0, true, false);
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_NO_CLOCK, "a word that never moved has no clock");
    b = sample(0u, true, false);
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_NO_CLOCK, "a zero word has no clock");
    b = sample(s0 + four_s, true, false);
    b.read_ok = false;
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_UNREAD, "an unread snapshot is not booked");
    a = sample(s0, true, true);
    a.waiting_known = false;
    b = sample(s0 + four_s, true, false);
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(!r.spans_start && near(r.busy_per_token, 0.06, 1e-6),
          "an unknown status state claims nothing");

    printf("idle window: the 32-bit word wraps\n");
    a = sample(0xFFFFFF00u, true, false);
    b = sample(0xFFFFFF00u + four_s, true, false);
    r = pn_tt_idle_window_judge(&a, &b, window, tokens, UNIT);
    CHECK(r.verdict == PN_TT_IDLE_OK && near(r.busy_per_token, 0.06, 1e-6),
          "a wrapped word still subtracts");

    printf("idle window: the gdn word 60 has two writers\n");
    CHECK(pn_tt_idle_window_word_shared("gdn") && pn_tt_idle_window_word_shared("gdn-member") &&
              pn_tt_idle_window_word_shared("gdn m1"), "gdn, gdn-member, gdn m1: shared");
    CHECK(!pn_tt_idle_window_word_shared("gdnc") && !pn_tt_idle_window_word_shared("gdngate") &&
              !pn_tt_idle_window_word_shared("eltwise") && !pn_tt_idle_window_word_shared(NULL),
          "gdnc, gdngate, eltwise: not shared");

    printf("\n%d checks, %d failed\n", g_checked, g_failed);
    return g_failed ? 1 : 0;
}
