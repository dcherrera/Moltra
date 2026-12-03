/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file usage_timings.h
 * @brief Writes the numbers-only `timings` object that rides inside a response's
 *        `usage`: how long prefill and generation took, and the rates.
 *
 * Field names follow llama.cpp's `timings` so a third-party tracker that already
 * reads that shape needs no mapping. Counts and durations only: no content, no
 * ids.
 *
 * @status Used by the non-streaming usage body and the stream usage chunk.
 * @issues None
 * @todo None
 */

#ifndef PN_SERVE_USAGE_TIMINGS_H
#define PN_SERVE_USAGE_TIMINGS_H

#include "json_writer.h"

/**
 * Append `"timings":{...}` (no leading comma) to `jw`.
 *
 * @param prompt_n      prompt tokens actually computed this turn (prompt_tokens
 *                      minus the tokens the prefix cache let it skip)
 * @param prompt_ms     wall time of the prefill, ms
 * @param predicted_n   generated tokens
 * @param predicted_ms  wall time of generation, ms
 *
 * A rate is `n / (ms / 1000)`; 0 when either side is 0 (never inf or NaN).
 * Thread-safe: yes
 */
void ut_write_timings(json_writer *jw, int prompt_n, double prompt_ms,
                      int predicted_n, double predicted_ms);

#endif /* PN_SERVE_USAGE_TIMINGS_H */
