/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_audio_post.c
 * @brief  Post-processing in closed form: peak normalise to -1 dBFS, raised-cosine fade values,
 *         silence trim around a tone (with the keep margin), crossfade gains summing to 1, and
 *         silence insert lengths.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/audio/audio_post.h"

#include <stdlib.h>
#include <string.h>

#include "audio_check.h"

static void check_normalize(void)
{
    float x[4] = { 0.1f, -0.5f, 0.25f, 0.0f }, z[2] = { 0.0f, 0.0f };
    double gain = pn_audio_normalize_peak(x, 4, -1.0);

    CHECK(fabs(pn_audio_peak(x, 4) - pow(10.0, -1.0 / 20.0)) < 1e-6, "peak at -1 dBFS (%g)", pn_audio_peak(x, 4));
    CHECK(fabs(x[1] / x[0] - (-5.0)) < 1e-5, "shape kept");
    CHECK(fabs(gain - pow(10.0, -1.0 / 20.0) / 0.5) < 1e-9, "gain");
    CHECK(pn_audio_normalize_peak(z, 2, -1.0) == 1.0 && z[0] == 0.0f, "silence untouched");
}

static void check_fade(void)
{
    float x[2 * 9];

    for (int i = 0; i < 18; i++)
        x[i] = 1.0f;
    pn_audio_fade(x, 9, 2, 4, 3);
    CHECK(x[0] == 0.0f && x[1] == 0.0f, "fade in starts at 0 (both channels)");
    CHECK(fabs(x[2 * 2] - 0.5f) < 1e-6, "fade in midpoint 0.5");
    CHECK(x[2 * 4] == 1.0f, "after fade in: untouched");
    CHECK(x[2 * 8] == 0.0f && x[2 * 8 + 1] == 0.0f, "fade out ends at 0");
    CHECK(fabs(x[2 * 7] - 0.25f) < 1e-6, "fade out 1/3 point = 0.25");
}

static void check_trim(void)
{
    int rate = 24000;
    size_t n = (size_t)rate, s, e;
    float *x = calloc(n, sizeof(float));

    for (size_t i = 6000; i < 12000; i++)
        x[i] = (float)(0.3 * sin(2 * M_PI * 440.0 * i / rate));
    x[100] = 1e-4f; /* below the threshold */
    pn_audio_trim_span(x, n, 1, rate, -50.0, 30.0, &s, &e);
    CHECK(s == 6000 - 720 && e == 12000 + 720, "trim span [%zu, %zu) keeps 30 ms each side", s, e);
    memset(x, 0, sizeof(float) * n);
    pn_audio_trim_span(x, n, 1, rate, -50.0, 30.0, &s, &e);
    CHECK(s == 0 && e == 0, "all quiet -> empty span");
    free(x);
}

static void check_joins(void)
{
    pn_pcm_buf b = { .channels = 1 };
    float ones[100];
    size_t worst = 0;

    for (int i = 0; i < 100; i++)
        ones[i] = 1.0f;
    CHECK(pn_pcm_append(&b, ones, 100) == 0, "append");
    CHECK(pn_pcm_append_crossfade(&b, ones, 100, 40) == 0, "crossfade");
    CHECK(b.frames == 160, "crossfade overlaps 40 frames (%zu)", b.frames);
    for (size_t i = 0; i < b.frames; i++)
        if (fabsf(b.data[i] - 1.0f) > 1e-6f)
            worst++;
    CHECK(worst == 0, "complementary gains sum to 1 (%zu off)", worst);
    CHECK(pn_audio_ms_frames(24000, 300.0) == 7200 && pn_audio_ms_frames(48000, 10.0) == 480, "ms -> frames");
    CHECK(pn_pcm_append_silence(&b, 7200) == 0 && b.frames == 7360 && b.data[7359] == 0.0f, "silence insert");
    pn_pcm_free(&b);
}

int main(void)
{
    check_normalize();
    check_fade();
    check_trim();
    check_joins();
    return check_report("test_audio_post");
}
