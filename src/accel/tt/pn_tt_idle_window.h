/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_idle_window.h
 * @brief The IDLE CLOCK's per-core window arithmetic, with the two snapshots' edge cases
 *        named instead of folded into a negative busy. No card, no USE_TT.
 *
 * Control word 60 is NCRISC's accumulated wait-for-work clock (16-tick units), credited only
 * when a wait ENDS and for the whole wait. So between two snapshots:
 *   - a wait in flight at the START snapshot is booked inside the window in full, including
 *     its pre-window part: idle is over-stated and busy is a LOWER bound (`spans_start`);
 *   - a wait in flight at the END snapshot is not booked yet: busy is an UPPER bound
 *     (`spans_end`);
 *   - a core not running at the start has no start word, and is excluded, never read as
 *     "idle since launch" (the old zero start);
 *   - idle beyond the window (or below zero) is CLIPPED and flagged: busy is reported in
 *     [0, window] and the raw words are printed so the cause can be seen.
 * "In flight" is read from the writer's status slot (state IDLE = inside the wait loop).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#ifndef PANTHEON_PN_TT_IDLE_WINDOW_H
#define PANTHEON_PN_TT_IDLE_WINDOW_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** One core at one snapshot. */
typedef struct pn_tt_idle_sample {
    bool read_ok;        /**< word 60 was read */
    bool running;        /**< the residency was running */
    bool waiting_known;  /**< the writer's status state was readable and recognised */
    bool waiting;        /**< the writer was inside its wait for work */
    uint32_t word;       /**< control word 60 */
} pn_tt_idle_sample;

typedef enum {
    PN_TT_IDLE_OK = 0,
    PN_TT_IDLE_UNREAD,               /**< a snapshot failed to read */
    PN_TT_IDLE_NOT_RUNNING_AT_START, /**< no start word: excluded */
    PN_TT_IDLE_NO_CLOCK              /**< the word is zero or never moved: no clock there */
} pn_tt_idle_verdict;

typedef struct pn_tt_idle_window_result {
    pn_tt_idle_verdict verdict;
    double idle_seconds;             /**< raw idle delta (may exceed the window) */
    double busy_per_token;           /**< clipped to [0, window] / tokens */
    bool spans_start;
    bool spans_end;
    bool clipped;
} pn_tt_idle_window_result;

/**
 * Judge one core's window.
 * @param seconds_per_unit  seconds per word-60 unit (16 / tick rate)
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
pn_tt_idle_window_result pn_tt_idle_window_judge(const pn_tt_idle_sample *start,
                                                 const pn_tt_idle_sample *end,
                                                 double window_seconds, double tokens,
                                                 double seconds_per_unit);

/**
 * True for a family whose word 60 has a SECOND writer: the gdn reader (BRISC) adds its whole
 * DELTA descriptors to word 60 (resident_gdn_reader.c kGdnClockDelta) beside NCRISC's idle
 * clock, so idle there reads idle + DELTA and the two non-atomic adds can lose updates. Its
 * busy is not booked (it read -11.33 ms/token at 28k). "gdn", "gdn-member", "gdn m<k>"; not
 * gdnc or gdngate, which are other programs. Moving the DELTA clock off word 60 moves a
 * shipped image, so it is its own change.
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
bool pn_tt_idle_window_word_shared(const char *family);

/** "" or a short flag string for a result: "<" lower bound, ">" upper bound, "!" clipped.
 *  Thread-safe: yes    Reentrant: yes    Signal-safe: yes */
const char *pn_tt_idle_window_flags(const pn_tt_idle_window_result *result);

#ifdef __cplusplus
}
#endif

#endif /* PANTHEON_PN_TT_IDLE_WINDOW_H */
