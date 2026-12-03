/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_q38_decode_defaults.c — which qwen35 loads get the fastest exact TT decode defaults
 * (qwen35moe_tt_decode_defaults.h), NO CARD.
 *
 * Qwen3.8-27B must get S3a on, the puller learning from forward 2, G2a's widen fold and A's
 * attention window; Ornith, Bonsai and Qwen3.6 must keep today's, because their gates never
 * ran with the new values. G2a defaults on only up to one draft a step (it costs a k3 verify
 * pass), G-sched and Gb only for plain decode. Build with -DPN_TT_Q38_DEFAULTS_RED to see it
 * fail (Ornith's shape expected on), or -DPN_TT_Q38_DEFAULTS_SPEC_RED (G2a on at k3, G-sched
 * and Gb at k1).
 */
#include "../src/models/qwen35moe_tt_decode_defaults.h"

#include <stdio.h>

static int g_failed, g_run;

static void check(int ok, const char *what)
{
    g_run++;
    if (!ok) {
        g_failed++;
        fprintf(stderr, "FAIL %s\n", what);
    }
}

static void check_shape(pn_qwen35_tt_model_shape shape, int want_q38, const char *what)
{
    static const int DRAFTS[] = { 0, 1, 2, 3, 15 };

    check(pn_qwen35_tt_is_qwen38_27b(&shape) == (want_q38 != 0), what);
    for (unsigned i = 0; i < sizeof(DRAFTS) / sizeof(DRAFTS[0]); i++) {
        const int k = DRAFTS[i];
        const pn_qwen35_tt_decode_defaults d = pn_qwen35_tt_decode_defaults_for(&shape, k);

        check(d.fuse_resadd == (want_q38 != 0), what);
        check(d.gdn_widen_fold == (want_q38 && k <= 1), what);
        check(d.attn_overlap == (want_q38 != 0), what);
        check(d.gdn_early_conv == (want_q38 && k == 0), what);
        check(d.gdn_state_home == (want_q38 && k == 0), what);
        check(d.dispatch_from == (want_q38 ? PN_QWEN35_TT_DISPATCH_FROM_Q38
                                           : PN_QWEN35_TT_DISPATCH_FROM_BASE), what);
    }
}

int main(void)
{
    /* The shapes the loader printed on the p150 (qwen35moe n_layer / n_embd). */
    const pn_qwen35_tt_model_shape q38 = { 1, 0, 64, 5120 };
    const pn_qwen35_tt_model_shape ornith = { 1, 0, 32, 4096 };
    const pn_qwen35_tt_model_shape qwen36 = { 0, 256, 40, 2048 };
    const pn_qwen35_tt_model_shape bonsai = { 1, 0, 40, 2048 };
    const pn_qwen35_tt_model_shape moe_q38_dims = { 0, 128, 64, 5120 };
    const pn_qwen35_tt_model_shape dense_experts = { 1, 8, 64, 5120 };
    const pn_qwen35_tt_model_shape q38_layers_only = { 1, 0, 64, 4096 };
    const pn_qwen35_tt_model_shape q38_embd_only = { 1, 0, 48, 5120 };

    check_shape(q38, 1, "Qwen3.8-27B: S3a on, learn from 2");
#ifdef PN_TT_Q38_DEFAULTS_RED
    check_shape(ornith, 1, "RED: Ornith expected on");
#else
    check_shape(ornith, 0, "Ornith keeps today's");
#endif
    check_shape(qwen36, 0, "Qwen3.6 MoE keeps today's");
    check_shape(bonsai, 0, "Bonsai keeps today's");
    check_shape(moe_q38_dims, 0, "a MoE at Qwen3.8's dims is not Qwen3.8");
    check_shape(dense_experts, 0, "dense with experts is not Qwen3.8");
    check_shape(q38_layers_only, 0, "64 layers at 4096 is not Qwen3.8");
    check_shape(q38_embd_only, 0, "5120 at 48 layers is not Qwen3.8");
    check(!pn_qwen35_tt_is_qwen38_27b(NULL), "NULL shape is not Qwen3.8");
    check(pn_qwen35_tt_decode_defaults_for(NULL, 0).dispatch_from ==
              PN_QWEN35_TT_DISPATCH_FROM_BASE,
          "NULL shape keeps today's");
#ifdef PN_TT_Q38_DEFAULTS_SPEC_RED
    check(pn_qwen35_tt_decode_defaults_for(&q38, 3).gdn_widen_fold, "RED: G2a expected on at k3");
    check(pn_qwen35_tt_decode_defaults_for(&q38, 1).gdn_early_conv,
          "RED: G-sched expected on at k1");
    check(pn_qwen35_tt_decode_defaults_for(&q38, 1).gdn_state_home, "RED: Gb expected on at k1");
#endif
    /* PN_TT_SPEC's value as the engine reads it: unset = 3, clamped 0..15. */
    check(pn_qwen35_tt_spec_drafts_from(NULL) == 3, "PN_TT_SPEC unset = 3 drafts");
    check(pn_qwen35_tt_spec_drafts_from("") == 3, "PN_TT_SPEC empty = 3 drafts");
    check(pn_qwen35_tt_spec_drafts_from("0") == 0, "PN_TT_SPEC=0 = plain");
    check(pn_qwen35_tt_spec_drafts_from("1") == 1, "PN_TT_SPEC=1");
    check(pn_qwen35_tt_spec_drafts_from("-2") == 0, "negative clamps to 0");
    check(pn_qwen35_tt_spec_drafts_from("40") == 15, "clamps to 15");
    printf("test_tt_q38_decode_defaults: %d checks, %d failed\n", g_run, g_failed);
    return g_failed ? 1 : 0;
}
