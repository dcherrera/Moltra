/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_arch.c
 * @brief  RIFE 4.25 tensor list (rife_arch.h).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */

#include "rife_arch.h"

#include <stdio.h>

const int pn_rife_block_channels[PN_RIFE_BLOCKS] = { 192, 128, 96, 64, 32 };
const int pn_rife_block_in[PN_RIFE_BLOCKS] = { 15, 28, 28, 28, 28 };
const int pn_rife_scale_list[PN_RIFE_BLOCKS] = { 16, 8, 4, 2, 1 };

static void put(pn_rife_tensor_spec *out, int *n, const char *name, int ndim, int64_t a, int64_t b, int64_t c,
                int64_t d)
{
    pn_rife_tensor_spec *t = &out[(*n)++];
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndim = ndim;
    t->shape[0] = a;
    t->shape[1] = b;
    t->shape[2] = c;
    t->shape[3] = d;
}

/* weight [o, i, k, k] + bias [o]; `transposed` writes torch's ConvTranspose layout [i, o, k, k] */
static void conv(pn_rife_tensor_spec *out, int *n, const char *prefix, int64_t i, int64_t o, int k, int transposed)
{
    char name[48];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    if (transposed)
        put(out, n, name, 4, i, o, k, k);
    else
        put(out, n, name, 4, o, i, k, k);
    snprintf(name, sizeof(name), "%s.bias", prefix);
    put(out, n, name, 1, o, 0, 0, 0);
}

int pn_rife_expected(pn_rife_tensor_spec *out)
{
    int n = 0;
    conv(out, &n, "encode.cnn0", 3, 16, 3, 0);
    conv(out, &n, "encode.cnn1", 16, 16, 3, 0);
    conv(out, &n, "encode.cnn2", 16, 16, 3, 0);
    conv(out, &n, "encode.cnn3", 16, PN_RIFE_HEAD_CH, 4, 1);
    for (int b = 0; b < PN_RIFE_BLOCKS; b++) {
        int64_t c = pn_rife_block_channels[b];
        char p[48];
        snprintf(p, sizeof(p), "block%d.conv0.0.0", b);
        conv(out, &n, p, pn_rife_block_in[b], c / 2, 3, 0);
        snprintf(p, sizeof(p), "block%d.conv0.1.0", b);
        conv(out, &n, p, c / 2, c, 3, 0);
        for (int r = 0; r < PN_RIFE_RESCONVS; r++) {
            snprintf(p, sizeof(p), "block%d.convblock.%d.conv", b, r);
            conv(out, &n, p, c, c, 3, 0);
            snprintf(p, sizeof(p), "block%d.convblock.%d.beta", b, r);
            put(out, &n, p, 4, 1, c, 1, 1);
        }
        snprintf(p, sizeof(p), "block%d.lastconv.0", b);
        conv(out, &n, p, c, 4 * PN_RIFE_OUT_CH, 4, 1);
    }
    return n;
}

int64_t pn_rife_numel(const pn_rife_tensor_spec *t)
{
    int64_t e = 1;
    for (int d = 0; d < t->ndim; d++)
        e *= t->shape[d];
    return e;
}
