/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file usage_timings.c
 * @brief See usage_timings.h.
 *
 * @status Complete.
 * @issues None
 * @todo None
 */

#include "usage_timings.h"

/* n tokens over ms milliseconds as a per-second rate; 0 when undefined. */
static double rate_per_second(int n, double ms)
{
    return (n > 0 && ms > 0.0) ? (double)n * 1000.0 / ms : 0.0;
}

/* ms per token; 0 when undefined. */
static double ms_per_token(int n, double ms)
{
    return (n > 0 && ms > 0.0) ? ms / (double)n : 0.0;
}

void ut_write_timings(json_writer *jw, int prompt_n, double prompt_ms,
                      int predicted_n, double predicted_ms)
{
    if (prompt_n < 0) prompt_n = 0;
    if (predicted_n < 0) predicted_n = 0;
    if (prompt_ms < 0.0) prompt_ms = 0.0;
    if (predicted_ms < 0.0) predicted_ms = 0.0;
    jw_printf(jw, "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.3f,"
                  "\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%d,\"predicted_ms\":%.3f,"
                  "\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.3f}",
              prompt_n, prompt_ms, ms_per_token(prompt_n, prompt_ms),
              rate_per_second(prompt_n, prompt_ms),
              predicted_n, predicted_ms, ms_per_token(predicted_n, predicted_ms),
              rate_per_second(predicted_n, predicted_ms));
}
