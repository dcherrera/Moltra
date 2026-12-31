/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_fsq.c
 * @brief  Implementation of the ACE-Step FSQ code <-> value maps.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_fsq.h"

#include <math.h>

static const int fsq_levels[PN_ACE_FSQ_DIMS] = {8, 8, 8, 5, 5, 5};

/* (float)d / ((L - 1) / 2.0f) - 1.0f rounded as the reference computes it in f32, as a table so -ffast-math
   (a reciprocal multiply) cannot move it by an ulp. */
static const float level8[8] = {-1.0f, -0.714285731f, -0.428571403f, -0.142857134f,
                                0.142857194f, 0.428571463f, 0.714285731f, 1.0f};
static const float level5[5] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};

int pn_ace_fsq_decode(int code, float out[PN_ACE_FSQ_DIMS])
{
    if (code < 0 || code >= PN_ACE_FSQ_CODES)
        return -1;
    int stride = 1;
    for (int d = 0; d < PN_ACE_FSQ_DIMS; d++) {
        int levels = fsq_levels[d], digit = (code / stride) % levels;
        out[d] = levels == 8 ? level8[digit] : level5[digit];
        stride *= levels;
    }
    return 0;
}

int pn_ace_fsq_encode(const float v[PN_ACE_FSQ_DIMS])
{
    int code = 0, stride = 1;
    for (int d = 0; d < PN_ACE_FSQ_DIMS; d++) {
        int levels = fsq_levels[d];
        float x = v[d] < -1.0f ? -1.0f : (v[d] > 1.0f ? 1.0f : v[d]);
        int digit = (int)lrintf((x + 1.0f) * (float)(levels - 1) / 2.0f);
        code += digit * stride;
        stride *= levels;
    }
    return code;
}

int pn_ace_fsq_quantize(const float raw[PN_ACE_FSQ_DIMS])
{
    int code = 0, stride = 1;
    for (int d = 0; d < PN_ACE_FSQ_DIMS; d++) {
        const int levels = fsq_levels[d];
        int digit = (int)floorf((float)(levels - 1) * (tanhf(raw[d]) + 1.0f) / 2.0f + 0.5f);
        digit = digit < 0 ? 0 : digit >= levels ? levels - 1 : digit;
        code += digit * stride;
        stride *= levels;
    }
    return code;
}

int pn_ace_code_of_token(int token_id)
{
    int code = token_id - PN_ACE_AUDIO_CODE_TOKEN0;
    return code >= 0 && code < PN_ACE_FSQ_CODES ? code : -1;
}
