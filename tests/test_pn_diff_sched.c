/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_pn_diff_sched.c
 * @brief  Flow-matching schedules and the Euler sampler: the Z-Image-Turbo table (8 steps, shift 3,
 *         the reference scheduler's values), shift 1 = linear, explicit tables and their checks,
 *         snapping, the Euler / x0 / renoise / CFG element ops, and the loop driver (a linear ODE with
 *         a known answer, a start index, the final-x0 step, cancel and model errors).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "lib/test.h"

#include "../src/diffusion/pn_diff_sampler.h"
#include "../src/diffusion/pn_diff_sched.h"

static void test_zimage_turbo_table(void) {
    /* diffusers FlowMatchEulerDiscreteScheduler, shift 3, 8 steps: 3t / (1 + 2t) of t = 1 - i/8 */
    const double want[9] = { 1.0, 21.0 / 22.0, 0.9, 5.0 / 6.0, 0.75, 9.0 / 14.0, 0.5, 0.3, 0.0 };
    pn_diff_sigmas s;
    ASSERT_INT_EQ(0, pn_diff_sched_flow(8, 3.0, &s));
    ASSERT_INT_EQ(8, s.n);
    for (int i = 0; i <= 8; i++)
        ASSERT_TRUE(s.sigma[i] == (float)want[i]);
}

static void test_shift_one_is_linear(void) {
    pn_diff_sigmas s;
    ASSERT_INT_EQ(0, pn_diff_sched_flow(4, 1.0, &s));
    ASSERT_TRUE(s.sigma[0] == 1.0f && s.sigma[1] == 0.75f && s.sigma[2] == 0.5f && s.sigma[3] == 0.25f &&
                s.sigma[4] == 0.0f);
    ASSERT_INT_EQ(-1, pn_diff_sched_flow(0, 3.0, &s));
    ASSERT_INT_EQ(-1, pn_diff_sched_flow(4, 0.0, &s));
}

static void test_table_and_snap(void) {
    const float ok[3] = { 1.0f, 0.5f, 0.25f }, rising[3] = { 1.0f, 0.5f, 0.6f }, zero[2] = { 1.0f, 0.0f };
    pn_diff_sigmas s;
    ASSERT_INT_EQ(0, pn_diff_sched_table(ok, 3, &s));
    ASSERT_TRUE(s.n == 3 && s.sigma[2] == 0.25f && s.sigma[3] == 0.0f);
    ASSERT_INT_EQ(-1, pn_diff_sched_table(rising, 3, &s));
    ASSERT_INT_EQ(-1, pn_diff_sched_table(zero, 2, &s));
    const float valid[4] = { 1.0f, 0.75f, 0.5f, 0.25f }, want[3] = { 0.9f, 0.625f, 0.1f };
    float out[3];
    ASSERT_INT_EQ(0, pn_diff_sched_snap(valid, 4, want, 3, out));
    ASSERT_TRUE(out[0] == 1.0f && out[1] == 0.75f && out[2] == 0.25f);   /* 0.625: tie -> the larger */
    const float up[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    ASSERT_INT_EQ(0, pn_diff_sched_snap(up, 4, want, 3, out));
    ASSERT_TRUE(out[0] == 1.0f && out[1] == 0.75f && out[2] == 0.25f);   /* the same in either list order */
}

static void test_element_ops(void) {
    float x[3] = { 1, 2, 3 }, v[3] = { -1, 0, 2 }, x0[3], n[3] = { 10, 20, 30 }, c[3] = { 1, 1, 1 }, u[3] = { 0, 2, 1 };
    pn_diff_euler_step(x, v, 3, 1.0f, 0.75f);
    ASSERT_TRUE(x[0] == 1.25f && x[1] == 2.0f && x[2] == 2.5f);
    pn_diff_flow_x0(x0, x, v, 3, 0.5f);
    ASSERT_TRUE(x0[0] == 1.75f && x0[1] == 2.0f && x0[2] == 1.5f);
    pn_diff_flow_renoise(x, x0, n, 3, 0.25f);
    ASSERT_TRUE(x[0] == 0.75f * 1.75f + 2.5f && x[2] == 0.75f * 1.5f + 7.5f);
    pn_diff_cfg(c, c, u, 3, 2.0f);
    ASSERT_TRUE(c[0] == 2.0f && c[1] == 0.0f && c[2] == 1.0f);
}

/* v = dx/dsigma = x: dx/x = dsigma, so x(sigma) = x(1) * e^(sigma - 1); Euler gives a product. */
static int model_identity(const float *x, float sigma, int step, float *v_out, void *model) {
    (void)sigma;
    int *calls = model;
    calls[step]++;
    v_out[0] = x[0];
    return step == 99 ? -1 : 0;
}

static int cancel_after_two(int done, int total, void *user) {
    int *seen = user;
    *seen = total;
    return done == 2;
}

static void test_euler_loop(void) {
    pn_diff_sigmas s;
    ASSERT_INT_EQ(0, pn_diff_sched_flow(8, 3.0, &s));
    float x[1] = { 1.0f }, v[1];
    int calls[PN_DIFF_MAX_STEPS] = { 0 };
    ASSERT_INT_EQ(PN_DIFF_OK, pn_diff_sample_euler(x, 1, &s, 0, model_identity, calls, v, NULL, NULL));
    double want = 1.0;
    for (int i = 0; i < 8; i++)
        want *= 1.0 + ((double)s.sigma[i + 1] - s.sigma[i]);
    ASSERT_TRUE(fabs(x[0] - want) < 1e-6);
    for (int i = 0; i < 8; i++)
        ASSERT_INT_EQ(1, calls[i]);
    /* start index 5: only steps 5..7 run */
    memset(calls, 0, sizeof(calls));
    x[0] = 1.0f;
    ASSERT_INT_EQ(PN_DIFF_OK, pn_diff_sample_euler(x, 1, &s, 5, model_identity, calls, v, NULL, NULL));
    ASSERT_TRUE(calls[4] == 0 && calls[5] == 1 && calls[7] == 1);
    /* the last step lands on sigma 0: x - 0.3 * v */
    x[0] = 2.0f;
    ASSERT_INT_EQ(PN_DIFF_OK, pn_diff_sample_euler(x, 1, &s, 7, model_identity, calls, v, NULL, NULL));
    ASSERT_TRUE(x[0] == 2.0f - 0.3f * 2.0f);
    int total = 0;
    x[0] = 1.0f;
    ASSERT_INT_EQ(PN_DIFF_CANCELLED, pn_diff_sample_euler(x, 1, &s, 0, model_identity, calls, v,
                                                          cancel_after_two, &total));
    ASSERT_INT_EQ(8, total);
    ASSERT_INT_EQ(PN_DIFF_ERROR, pn_diff_sample_euler(x, 1, &s, 8, model_identity, calls, v, NULL, NULL));
}

int main(void) {
    printf("Diffusion schedule + sampler tests\n");
    RUN_TEST(zimage_turbo_table);
    RUN_TEST(shift_one_is_linear);
    RUN_TEST(table_and_snap);
    RUN_TEST(element_ops);
    RUN_TEST(euler_loop);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
