/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_dcw.c
 * @brief  DCW correction (see acestep_dcw.h): one-level Haar DWT / IDWT along time and the per-band push.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_dcw.h"

#include <stddef.h>

#define INV_SQRT2 0.70710678118654752440f

void pn_ace_dcw_defaults(pn_ace_dcw *d)
{
    d->mode = PN_ACE_DCW_DOUBLE;
    d->scaler = 0.05f;
    d->high_scaler = 0.02f;
    d->on_final = 1;
}

long pn_ace_dcw_scratch(int T, int C)
{
    return 4L * ((T + 1) / 2) * C;
}

/* src[T][C] -> L, H [(T + 1) / 2][C]; a missing odd partner is 0. */
static void haar_fwd(const float *src, int T, int C, float *L, float *H)
{
    for (int i = 0; 2 * i < T; i++) {
        const float *a = src + (size_t)(2 * i) * C;
        float *l = L + (size_t)i * C, *h = H + (size_t)i * C;
        if (2 * i + 1 < T) {
            const float *b = a + C;
            for (int c = 0; c < C; c++) {
                l[c] = (a[c] + b[c]) * INV_SQRT2;
                h[c] = (a[c] - b[c]) * INV_SQRT2;
            }
        } else {
            for (int c = 0; c < C; c++)
                l[c] = h[c] = a[c] * INV_SQRT2;
        }
    }
}

/* L, H -> out[T][C]; the padded frame of an odd T is dropped. */
static void haar_inv(const float *L, const float *H, int T, int C, float *out)
{
    for (int i = 0; 2 * i < T; i++) {
        const float *l = L + (size_t)i * C, *h = H + (size_t)i * C;
        float *a = out + (size_t)(2 * i) * C;
        for (int c = 0; c < C; c++)
            a[c] = (l[c] + h[c]) * INV_SQRT2;
        if (2 * i + 1 < T)
            for (int c = 0; c < C; c++)
                a[C + c] = (l[c] - h[c]) * INV_SQRT2;
    }
}

static void push(float *xb, const float *yb, size_t n, float s)
{
    if (s != 0.0f)
        for (size_t i = 0; i < n; i++)
            xb[i] = xb[i] + s * (xb[i] - yb[i]);
}

int pn_ace_dcw_apply(const pn_ace_dcw *d, float *x, const float *y, int T, int C, float t, float *scratch)
{
    if (!d || !x || !y || T <= 0 || C <= 0)
        return -1;
    float s_low = 0.0f, s_high = 0.0f;
    switch (d->mode) {
    case PN_ACE_DCW_OFF:
        return 0;
    case PN_ACE_DCW_PIX:
        push(x, y, (size_t)T * C, d->scaler);
        return 0;
    case PN_ACE_DCW_LOW:
        s_low = t * d->scaler;
        break;
    case PN_ACE_DCW_HIGH:
        s_high = (1.0f - t) * d->scaler;
        break;
    case PN_ACE_DCW_DOUBLE:
        s_low = t * d->scaler;
        s_high = (1.0f - t) * d->high_scaler;
        break;
    default:
        return -1;
    }
    if (s_low == 0.0f && s_high == 0.0f)
        return 0;
    if (!scratch)
        return -1;
    const size_t nb = (size_t)((T + 1) / 2) * C;
    float *xl = scratch, *xh = xl + nb, *yl = xh + nb, *yh = yl + nb;
    haar_fwd(x, T, C, xl, xh);
    haar_fwd(y, T, C, yl, yh);
    push(xl, yl, nb, s_low);
    push(xh, yh, nb, s_high);
    haar_inv(xl, xh, T, C, x);
    return 0;
}
