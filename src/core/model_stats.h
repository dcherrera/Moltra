/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   model_stats.h
 * @brief  A loaded model's live speed, for pn_model_status_get (moltra.h) and the Local loaded rows: the real-time
 *         factor of its audio requests (transcription, speech: wall seconds per second of audio, the last one and
 *         the median of the last PN_MODEL_STATS_RTF), the audio seconds since load, and the last request's decode
 *         speed (text models). Every request path that finishes one notes it here; nothing else writes them.
 *
 *         Thread-safe: one lock for all models (a note is a few stores per request).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_MODEL_STATS_H
#define PN_MODEL_STATS_H

#define PN_MODEL_STATS_RTF 32

typedef struct {
    double rtf[PN_MODEL_STATS_RTF];   /* the last ones, a ring */
    int n_rtf, next_rtf;
    double rtf_last, audio_s_total;
    double decode_tok_s;
} pn_model_stats;

struct pn_model;

/** An audio request finished: `wall_s` to run it for `audio_s` of audio (in or out). Ignored for no audio. */
void pn_model_note_audio(struct pn_model *model, double wall_s, double audio_s);

/** A text request finished: `tokens` decoded in `decode_s`. Ignored for none. */
void pn_model_note_decode(struct pn_model *model, int tokens, double decode_s);

/** Copy them into the status fields (rtf_last, rtf_p50, audio_s_total, decode_tok_s). */
void pn_model_stats_read(const struct pn_model *model, double *rtf_last, double *rtf_p50, double *audio_s_total,
                         double *decode_tok_s);

#endif /* PN_MODEL_STATS_H */
