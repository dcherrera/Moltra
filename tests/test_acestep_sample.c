/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_acestep_sample.c
 * @brief  The ACE-Step turbo sampler loop on toy velocity fields: a constant field lands on the closed form
 *         x0 = noise - v (t0 = 1); the 8 timesteps are shift 3's turbo table; each step's DiT input is the context
 *         then x_t per frame; DCW runs after every step but the last, from the step's clean estimate x - v t; the
 *         noise is the seed's bf16 Philox draw; cancelling stops the loop.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/diffusion/pn_diff_rng.h"
#include "../src/models/acestep_sample.h"

#define T 7
#define OC 4
#define CC 3
#define N (T * OC)

static int failures;
#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                      \
            printf(__VA_ARGS__);                                                                             \
            printf("\n");                                                                                    \
            failures++;                                                                                      \
        }                                                                                                    \
    } while (0)

typedef struct {
    float field[N], ctx[T * CC], x[N], t[16];
    int calls, ctx_ok, x_ok, linear;  /* linear: v = x (else the constant field) */
} toy;

static int velocity(const float *xin, float t, int step, float *v, void *p)
{
    toy *s = p;
    s->t[step] = t;
    s->calls++;
    for (int f = 0; f < T; f++) {
        s->ctx_ok &= memcmp(xin + f * (CC + OC), s->ctx + f * CC, sizeof(float) * CC) == 0;
        if (step == 0)
            s->x_ok &= memcmp(xin + f * (CC + OC) + CC, s->x + f * OC, sizeof(float) * OC) == 0;
        for (int c = 0; c < OC; c++)
            v[f * OC + c] = s->linear ? xin[f * (CC + OC) + CC + c] : s->field[f * OC + c];
    }
    return 0;
}

static int stop_at = -1;
static int on_step(int done, int total, void *u)
{
    (void)total, (void)u;
    return done == stop_at;
}

static float noise_dump[N];
static void dump(const char *name, const float *d, int rows, int cols, void *u)
{
    (void)u;
    if (strcmp(name, "noise") == 0 && rows * cols == N)
        memcpy(noise_dump, d, sizeof(noise_dump));
}

static void setup(toy *s, int linear, uint64_t seed)
{
    memset(s, 0, sizeof(*s));
    s->ctx_ok = s->x_ok = 1;
    s->linear = linear;
    unsigned r = 9u;
    for (int i = 0; i < N; i++)
        s->field[i] = (float)((r = r * 1664525u + 1013904223u) >> 9) / 8388608.0f - 1.0f;
    for (int i = 0; i < T * CC; i++)
        s->ctx[i] = (float)i * 0.25f - 1.0f;
    pn_diff_rng g;
    pn_diff_rng_seed(&g, seed);
    pn_diff_rng_randn(&g, s->x, N, 1);
}

static void test_constant_field(void)
{
    toy s;
    setup(&s, 0, 42);
    pn_ace_sample_opts o;
    pn_ace_sample_defaults(&o);
    o.seed = 42;
    o.dcw.mode = PN_ACE_DCW_OFF;
    float x0[N];
    CHECK(pn_ace_sample_loop(T, OC, CC, s.ctx, &o, velocity, &s, x0, NULL, NULL, dump, NULL) == PN_DIFF_OK, "run");
    CHECK(s.calls == 8 && s.ctx_ok && s.x_ok, "calls %d, context packed %d, x_t packed %d", s.calls, s.ctx_ok, s.x_ok);
    CHECK(memcmp(noise_dump, s.x, sizeof(noise_dump)) == 0, "the noise is not the seed's bf16 draw");
    double err = 0;
    for (int i = 0; i < N; i++)
        err = fmax(err, fabs(x0[i] - ((double)s.x[i] - s.field[i])));
    CHECK(err < 1e-6, "constant field: x0 off the closed form noise - v by %.3g", err);
    /* the turbo shift-3 table, as the C reference computes it in f32 */
    for (int i = 0; i < 8; i++) {
        const float t = 1.0f - (float)i / 8.0f, want = 3.0f * t / (1.0f + 2.0f * t);
        CHECK(fabsf(s.t[i] - want) <= 1.2e-7f * want, "t[%d] = %.9g, want %.9g", i, s.t[i], want);
    }
    CHECK(fabsf(s.t[1] - 0.95454544f) < 1e-7f && fabsf(s.t[7] - 0.3f) < 1e-7f, "t[1] %.9g t[7] %.9g", s.t[1], s.t[7]);
}

/* The same loop by hand: Euler, then DCW from x - v t at the step's t; the last step x - v t. v = x. */
static void manual(const float *noise, const pn_ace_sample_opts *o, const float *ts, float *x0)
{
    float x[N], v[N], den[N], scratch[4 * ((T + 1) / 2) * OC];
    memcpy(x, noise, sizeof(x));
    for (int i = 0; i < 8; i++) {
        memcpy(v, x, sizeof(v));
        if (i == 7) {
            pn_diff_flow_x0(x0, x, v, N, ts[i]);
            return;
        }
        pn_diff_flow_x0(den, x, v, N, ts[i]);
        pn_diff_euler_step(x, v, N, ts[i], ts[i + 1]);
        pn_ace_dcw_apply(&o->dcw, x, den, T, OC, ts[i], scratch);
    }
}

static void test_dcw_wiring(void)
{
    toy s;
    setup(&s, 1, 7);
    pn_ace_sample_opts o;
    pn_ace_sample_defaults(&o);
    o.seed = 7;
    o.dcw.scaler = 0.5f;  /* strong, so a wrong band or t shows */
    o.dcw.high_scaler = 0.3f;
    float x0[N], want[N], off[N];
    CHECK(pn_ace_sample_loop(T, OC, CC, s.ctx, &o, velocity, &s, x0, NULL, NULL, NULL, NULL) == PN_DIFF_OK, "run");
    manual(s.x, &o, s.t, want);
    CHECK(memcmp(x0, want, sizeof(x0)) == 0, "DCW run differs from Euler + DCW(x - v t, t) by hand");
    toy s2;
    setup(&s2, 1, 7);
    o.dcw.mode = PN_ACE_DCW_OFF;
    CHECK(pn_ace_sample_loop(T, OC, CC, s2.ctx, &o, velocity, &s2, off, NULL, NULL, NULL, NULL) == PN_DIFF_OK, "run");
    CHECK(memcmp(x0, off, sizeof(x0)) != 0, "DCW changed nothing");
}

static void test_cancel(void)
{
    toy s;
    setup(&s, 0, 1);
    pn_ace_sample_opts o;
    pn_ace_sample_defaults(&o);
    float x0[N];
    stop_at = 3;
    CHECK(pn_ace_sample_loop(T, OC, CC, s.ctx, &o, velocity, &s, x0, on_step, NULL, NULL, NULL) == PN_DIFF_CANCELLED &&
              s.calls == 3,
          "cancel after step 3: calls %d", s.calls);
    stop_at = -1;
    o.steps = 0;
    CHECK(pn_ace_sample_loop(T, OC, CC, s.ctx, &o, velocity, &s, x0, NULL, NULL, NULL, NULL) == PN_DIFF_ERROR,
          "0 steps accepted");
}

/* The cover switch: steps before switch_step see the first context, the rest the second. */
static int seen[16];
static float ctx_b[T * CC];
static int which_context(const float *xin, float t, int step, float *v, void *p)
{
    (void)t, (void)p;
    seen[step] = memcmp(xin, ctx_b, sizeof(float) * CC) == 0 ? 2 : 1;
    memset(v, 0, sizeof(float) * N);
    return 0;
}

static void test_switch(void)
{
    toy s;
    setup(&s, 0, 3);
    for (int i = 0; i < T * CC; i++)
        ctx_b[i] = 7.0f + (float)i;
    pn_ace_sample_opts o;
    pn_ace_sample_defaults(&o);
    o.context_after = ctx_b;
    o.switch_step = 3;
    float x0[N];
    CHECK(pn_ace_sample_loop(T, OC, CC, s.ctx, &o, which_context, &s, x0, NULL, NULL, NULL, NULL) == PN_DIFF_OK, "run");
    int ok = 1;
    for (int i = 0; i < 8; i++)
        ok &= seen[i] == (i < 3 ? 1 : 2);
    CHECK(ok, "contexts by step: %d %d %d %d %d %d %d %d", seen[0], seen[1], seen[2], seen[3], seen[4], seen[5],
          seen[6], seen[7]);
}

int main(void)
{
    test_constant_field();
    test_dcw_wiring();
    test_cancel();
    test_switch();
    if (failures) {
        printf("test_acestep_sample: %d FAILED\n", failures);
        return 1;
    }
    printf("test_acestep_sample: all passed\n");
    return 0;
}
