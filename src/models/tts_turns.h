/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tts_turns.h
 * @brief  Several narration requests on one loaded speech model: admission (at most cap requests live at
 *         once, the rest wait in arrival order) and the model's turns (one chunk renders at a time; the next
 *         turn goes to the waiting request whose listener runs out of audio first, ties by arrival).
 * @status None
 * @issues None
 * @todo   None
 *
 * Every chunk still renders alone, through the same calls as a single request, so each request's audio is
 * exactly what it would be on its own; only the order of chunks on the device changes.
 */
#ifndef PN_MODELS_TTS_TURNS_H
#define PN_MODELS_TTS_TURNS_H

#define PN_TTS_MAX_SESSIONS 8      /* the most requests one model takes at once */
#define PN_TTS_FIRST_AUDIO_S 0.25  /* a new request's first chunk is due this long after it arrives */

typedef struct pn_tts_turns pn_tts_turns;

/** Turns for one model, cap 1 (one request at a time). NULL on no memory. */
pn_tts_turns *pn_tts_turns_new(void);
void pn_tts_turns_free(pn_tts_turns *t);

/** Set the cap (clamped to [1, PN_TTS_MAX_SESSIONS]); returns it. Live requests over a lowered cap finish. */
int pn_tts_turns_cap(pn_tts_turns *t, int want);

/** A request starts: waits (arrival order) while cap requests are live. */
void pn_tts_turns_enter(pn_tts_turns *t);
void pn_tts_turns_leave(pn_tts_turns *t);

/** The device for one chunk: waits until it is free and this caller has the earliest due time (monotonic
 *  seconds; ties by arrival). Give it back with pn_tts_turns_give. */
void pn_tts_turns_take(pn_tts_turns *t, double due);
void pn_tts_turns_give(pn_tts_turns *t);

/** Monotonic seconds (the clock due times are on). */
double pn_tts_turns_now(void);

#endif /* PN_MODELS_TTS_TURNS_H */
