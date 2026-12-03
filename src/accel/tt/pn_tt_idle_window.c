/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_idle_window.c
 * @brief The IDLE CLOCK's per-core window arithmetic (see pn_tt_idle_window.h).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#include "pn_tt_idle_window.h"

#include <string.h>

pn_tt_idle_window_result pn_tt_idle_window_judge(const pn_tt_idle_sample *start,
                                                 const pn_tt_idle_sample *end,
                                                 double window_seconds, double tokens,
                                                 double seconds_per_unit)
{
    pn_tt_idle_window_result r;
    double busy;

    memset(&r, 0, sizeof(r));
    if (!start || !end || !start->read_ok || !end->read_ok || tokens <= 0.0) {
        r.verdict = PN_TT_IDLE_UNREAD;
        return r;
    }
    if (!start->running) {
        r.verdict = PN_TT_IDLE_NOT_RUNNING_AT_START;
        return r;
    }
    if (end->word == 0u || end->word == start->word) {
        r.verdict = PN_TT_IDLE_NO_CLOCK;
        return r;
    }
    r.verdict = PN_TT_IDLE_OK;
    r.idle_seconds = (double)(uint32_t)(end->word - start->word) * seconds_per_unit;
    r.spans_start = start->waiting_known && start->waiting;
    r.spans_end = end->waiting_known && end->waiting;
    busy = window_seconds - r.idle_seconds;
    if (busy < 0.0) {
        busy = 0.0;
        r.clipped = true;
    } else if (busy > window_seconds) {
        busy = window_seconds;
        r.clipped = true;
    }
    r.busy_per_token = busy / tokens;
    return r;
}

bool pn_tt_idle_window_word_shared(const char *family)
{
    if (!family || strncmp(family, "gdn", 3) != 0)
        return false;
    return family[3] == '\0' || family[3] == '-' || family[3] == ' ';
}

const char *pn_tt_idle_window_flags(const pn_tt_idle_window_result *result)
{
    static const char *const flags[8] = { "", "<", ">", "<>", "!", "<!", ">!", "<>!" };

    if (!result || result->verdict != PN_TT_IDLE_OK)
        return "";
    return flags[(result->spans_start ? 1 : 0) | (result->spans_end ? 2 : 0) |
                 (result->clipped ? 4 : 0)];
}
