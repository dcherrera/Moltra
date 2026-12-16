/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 port plan 3.1: hyper-connection mixer and combine (spec §2.3) on a worked example
 * (4 streams of 4, rank 2; expected values computed independently in float64), the merged
 * and split weight forms, BF16 weights (pn_qdot BF16), and the head mixer (no inject).
 */
#include "lib/test.h"
#include "../src/models/qwen4exp.h"
#include "../src/formats/gguf_encode.h"

#include <string.h>

static const float X0[16] = { -0.705f, -1.397f, 0.604f, -1.71f, 0.144f, -0.537f, -1.768f, 0.03f,
    -1.85f, -0.265f, -1.721f, -1.637f, -0.302f, 1.307f, -1.505f, -1.107f };
static const float G0[16] = { 1.051f, 1.179f, 1.031f, 0.959f, 1.191f, 0.819f, 1.143f, 0.916f,
    0.858f, 0.847f, 0.923f, 1.126f, 0.872f, 1.033f, 1.056f, 0.949f };
static const float DJ[96] = { 0.095f, -0.874f, -0.881f, -0.588f, 0.361f, -0.145f, -0.372f, 0.171f,
    -0.094f, -0.4f, 0.589f, 0.398f, -0.512f, 0.149f, 0.05f, 0.75f, 0.459f, -0.424f, 0.96f,
    -0.764f, -0.164f, 0.514f, -0.696f, -0.022f, -0.922f, 0.336f, 0.529f, 0.146f, 0.751f, -0.373f,
    0.391f, 0.189f, 0.16f, -0.088f, 0.68f, 0.889f, -0.052f, 0.328f, -0.879f, 0.403f, 0.294f,
    0.986f, 0.644f, -0.431f, -0.228f, 0.337f, -0.955f, -0.077f, -0.664f, -0.766f, -0.882f,
    0.536f, -0.741f, -0.505f, -0.218f, 0.743f, -0.839f, -0.102f, 0.099f, 0.767f, 0.639f, 0.728f,
    -0.443f, -0.169f, -0.282f, 0.768f, 0.915f, -0.698f, -0.648f, -0.536f, -0.533f, -0.03f, 0.178f,
    -0.475f, -0.992f, -0.162f, -0.261f, 0.133f, 0.906f, 0.381f, 0.031f, 0.235f, 0.352f, -0.892f,
    0.799f, 0.56f, 0.749f, 0.596f, -0.215f, -0.202f, -0.793f, 0.269f, -0.876f, -0.865f, -0.582f,
    -0.675f };
static const float UP[32] = { -0.32f, -0.895f, -1.0f, -0.697f, -0.797f, -0.273f, -0.949f, 0.749f,
    0.228f, -0.703f, -0.495f, -0.305f, -0.272f, -0.754f, 0.698f, 0.986f, -0.068f, -0.032f,
    -0.828f, -0.796f, -0.315f, -0.47f, 0.658f, -0.677f, -0.954f, 0.902f, 0.057f, -0.707f, 0.086f,
    -0.946f, 0.056f, 0.957f };
static const float Y[4] = { 0.727f, 0.392f, -0.478f, -0.267f };
static const float M_WANT[4] = { -0.20466159f, -0.0795639076f, -0.446217121f, -0.449455204f };
static const float INJ_WANT[4] = { 0.538280231f, 0.550842798f, 0.39630556f, 0.173994345f };
static const float XC_WANT[16] = { 0.213073434f, -0.901972784f, 0.000369874528f, -2.04717415f,
    1.06631743f, -0.0396844141f, -2.37442054f, -0.30873281f, -0.980799224f, 0.203674971f,
    -2.29249652f, -1.95622504f, 0.488087864f, 1.73301712f, -2.02448005f, -1.39716982f };

static pn_qwen4exp_hparams hp4(void) {
    pn_qwen4exp_hparams hp;
    memset(&hp, 0, sizeof(hp));
    hp.n_embd = 4;
    hp.hc_count = 4;
    hp.hc_low_rank = 2;
    hp.rms_eps = 1e-6f;
    return hp;
}

static pn_qwen4exp_tensor f32(const void *data, uint64_t ne0, uint64_t ne1, pn_gguf_quant type) {
    pn_qwen4exp_tensor t = { data, type, ne1 > 1 ? 2 : 1, { ne0, ne1, 1, 1 } };
    return t;
}

static void test_worked_example(void) {
    const pn_qwen4exp_hparams hp = hp4();
    pn_qwen4exp_tensor norm = f32(G0, 16, 1, GGUF_QUANT_F32), up = f32(UP, 2, 16, GGUF_QUANT_F32);
    pn_qwen4exp_tensor dj = f32(DJ, 16, 6, GGUF_QUANT_F32);
    pn_qwen4exp_hc_weights w = { &norm, &up, &dj, NULL, NULL };
    float scratch[256], m[4], inj[4], X[16];
    ASSERT_TRUE(pn_qwen4exp_hc_scratch_floats(&hp) <= 256);
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &w, X0, m, inj, scratch), 0);
    for (int i = 0; i < 4; i++) {
        ASSERT_FLT_NEAR(m[i], M_WANT[i], 2e-6f);
        ASSERT_FLT_NEAR(inj[i], INJ_WANT[i], 2e-6f);
    }
    memcpy(X, X0, sizeof(X));
    pn_qwen4exp_hc_combine(&hp, X, Y, INJ_WANT);
    for (int i = 0; i < 16; i++)
        ASSERT_FLT_NEAR(X[i], XC_WANT[i], 2e-6f);
}

/* split [down ; inject] gives the same bits as merged; the head mixer has no inject */
static void test_split_form_and_head(void) {
    const pn_qwen4exp_hparams hp = hp4();
    pn_qwen4exp_tensor norm = f32(G0, 16, 1, GGUF_QUANT_F32), up = f32(UP, 2, 16, GGUF_QUANT_F32);
    pn_qwen4exp_tensor dj = f32(DJ, 16, 6, GGUF_QUANT_F32);
    pn_qwen4exp_tensor d = f32(DJ, 16, 2, GGUF_QUANT_F32), j = f32(DJ + 32, 16, 4, GGUF_QUANT_F32);
    pn_qwen4exp_hc_weights merged = { &norm, &up, &dj, NULL, NULL };
    pn_qwen4exp_hc_weights split = { &norm, &up, NULL, &d, &j };
    pn_qwen4exp_hc_weights head = { &norm, &up, NULL, &d, NULL };
    float s[256], m1[4], m2[4], m3[4], i1[4], i2[4];
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &merged, X0, m1, i1, s), 0);
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &split, X0, m2, i2, s), 0);
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &head, X0, m3, NULL, s), 0);
    ASSERT_INT_EQ(memcmp(m1, m2, sizeof(m1)), 0);
    ASSERT_INT_EQ(memcmp(i1, i2, sizeof(i1)), 0);
    ASSERT_INT_EQ(memcmp(m1, m3, sizeof(m1)), 0);
    pn_qwen4exp_hc_weights broken = { &norm, &up, NULL, NULL, NULL };
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &broken, X0, m3, NULL, s), -1);
}

/* BF16 weights == F32 weights holding the same bf16-rounded values (the F32 matvec may sum in
 * another order, so to rounding) */
static void test_bf16_weights(void) {
    const pn_qwen4exp_hparams hp = hp4();
    uint16_t dj16[96], up16[32];
    float djr[96], upr[32];
    pn_encode_bf16(DJ, dj16, 96);
    pn_encode_bf16(UP, up16, 32);
    for (int i = 0; i < 96; i++) {
        uint32_t u = (uint32_t)dj16[i] << 16;
        memcpy(&djr[i], &u, 4);
    }
    for (int i = 0; i < 32; i++) {
        uint32_t u = (uint32_t)up16[i] << 16;
        memcpy(&upr[i], &u, 4);
    }
    pn_qwen4exp_tensor norm = f32(G0, 16, 1, GGUF_QUANT_F32);
    pn_qwen4exp_tensor ub = f32(up16, 2, 16, GGUF_QUANT_BF16), uf = f32(upr, 2, 16, GGUF_QUANT_F32);
    pn_qwen4exp_tensor db = f32(dj16, 16, 6, GGUF_QUANT_BF16), df = f32(djr, 16, 6, GGUF_QUANT_F32);
    pn_qwen4exp_hc_weights wb = { &norm, &ub, &db, NULL, NULL }, wf = { &norm, &uf, &df, NULL, NULL };
    float s[256], mb[4], mf[4], ib[4], i_f[4];
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &wb, X0, mb, ib, s), 0);
    ASSERT_INT_EQ(pn_qwen4exp_hc_mix(&hp, &wf, X0, mf, i_f, s), 0);
    for (int i = 0; i < 4; i++) {
        ASSERT_FLT_NEAR(mb[i], mf[i], 1e-6f);
        ASSERT_FLT_NEAR(ib[i], i_f[i], 1e-6f);
    }
    ASSERT_TRUE(mb[0] != 0.0f && ib[0] != 0.0f);
}

int main(void) {
    printf("test_qwen4exp_hc\n");
    RUN_TEST(worked_example);
    RUN_TEST(split_form_and_head);
    RUN_TEST(bf16_weights);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
