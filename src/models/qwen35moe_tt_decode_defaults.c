/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file qwen35moe_tt_decode_defaults.c
 * @brief Implementation of the per-model TT decode defaults (qwen35moe_tt_decode_defaults.h).
 *
 * @status None
 * @issues None
 * @todo None
 */
#include "qwen35moe_tt_decode_defaults.h"

#include <stddef.h>
#include <stdlib.h>

bool pn_qwen35_tt_is_qwen38_27b(const pn_qwen35_tt_model_shape *shape)
{
    return shape != NULL && shape->dense_ffn && shape->n_expert == 0 && shape->n_layer == 64 &&
           shape->n_embd == 5120;
}

int pn_qwen35_tt_spec_drafts_from(const char *spec_env)
{
    const long k = spec_env && *spec_env ? strtol(spec_env, NULL, 10)
                                         : PN_QWEN35_TT_SPEC_DRAFTS_DEFAULT;

    return k < 0 ? 0 : k > 15 ? 15 : (int)k;
}

pn_qwen35_tt_decode_defaults pn_qwen35_tt_decode_defaults_for(const pn_qwen35_tt_model_shape *shape,
                                                              int spec_drafts)
{
    pn_qwen35_tt_decode_defaults d = { false, PN_QWEN35_TT_DISPATCH_FROM_BASE, false, false,
                                       false, false };

    if (pn_qwen35_tt_is_qwen38_27b(shape)) {
        d.fuse_resadd = true;
        d.dispatch_from = PN_QWEN35_TT_DISPATCH_FROM_Q38;
        d.gdn_widen_fold = spec_drafts <= 1;
        d.attn_overlap = true;
        d.gdn_early_conv = spec_drafts == 0;
        d.gdn_state_home = spec_drafts == 0;
    }
    return d;
}
