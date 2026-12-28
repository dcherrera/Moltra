/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_model_stats.c
 * @brief  A loaded model's live speed (model_stats.h) through pn_model_status_get: none before any request; each
 *         audio request's real-time factor (the last one, the median of the last 32), the audio seconds since load;
 *         a text request's decode speed; requests with no audio or no tokens leave them alone.
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"

static int failures;

#define CHECK(cond, msg)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

static int near(double a, double b)
{
    return fabs(a - b) < 1e-9;
}

int main(void)
{
    static pn_model m;
    pn_model_status st;
    memset(&m, 0, sizeof(m));
    CHECK(pn_model_status_get(&m, &st) == 0 && st.rtf_last == 0 && st.rtf_p50 == 0 && st.audio_s_total == 0 &&
              st.decode_tok_s == 0, "nothing before a request");

    pn_model_note_audio(&m, 2.0, 4.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.rtf_last, 0.5) && near(st.rtf_p50, 0.5) && near(st.audio_s_total, 4.0), "one request");
    pn_model_note_audio(&m, 1.0, 4.0);
    pn_model_note_audio(&m, 3.0, 4.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.rtf_last, 0.75), "the last request's factor");
    CHECK(near(st.rtf_p50, 0.5), "the median of 0.25, 0.5, 0.75");
    CHECK(near(st.audio_s_total, 12.0), "the seconds add up");
    pn_model_note_audio(&m, 4.0, 4.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.rtf_p50, 0.625), "an even count: the mean of the middle two (0.5, 0.75)");

    pn_model_note_audio(&m, 1.0, 0.0);    /* no audio */
    pn_model_note_audio(&m, -1.0, 4.0);   /* no time */
    pn_model_note_audio(NULL, 1.0, 1.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.rtf_last, 1.0) && near(st.audio_s_total, 16.0), "no audio or no time: not noted");

    for (int i = 0; i < 40; i++)   /* the median is of the last 32: 8 .. 39 */
        pn_model_note_audio(&m, (double)i, 1.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.rtf_last, 39.0) && near(st.rtf_p50, 23.5), "the median of the last 32 only");

    pn_model_note_decode(&m, 100, 2.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.decode_tok_s, 50.0), "decode: tokens per second of the last request");
    pn_model_note_decode(&m, 0, 1.0);
    pn_model_note_decode(&m, 10, 0.0);
    pn_model_status_get(&m, &st);
    CHECK(near(st.decode_tok_s, 50.0), "no tokens or no time: not noted");

    if (failures) {
        fprintf(stderr, "test_model_stats: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_model_stats: ok\n");
    return 0;
}
