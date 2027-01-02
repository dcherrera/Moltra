/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_kld_math.c
 * @brief tools/kld/kld_math.c (llama-perplexity's KL arithmetic) against independent double-precision formulas:
 *        the base-row encoding, KL(p || q) of known distributions, the -16 cutoff, same-top, and the summary.
 *        The red build (-DKLD_RED=1, the KL term's sign flipped) must fail.
 * @status complete
 * @issues None
 * @todo None
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tools/kld/kld_math.h"

static int fails;

#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } } while (0)

/* log softmax in double. */
static void log_softmax_d(const float *x, int n, double *out)
{
    double m = x[0], s = 0;
    for (int i = 1; i < n; i++)
        m = x[i] > m ? x[i] : m;
    for (int i = 0; i < n; i++)
        s += exp((double)x[i] - m);
    for (int i = 0; i < n; i++)
        out[i] = (double)x[i] - m - log(s);
}

/* KL(softmax(a) || softmax(b)) in double, terms with log p <= -16 left out (llama.cpp's cutoff). */
static double kl_d(const float *a, const float *b, int n)
{
    double la[64], lb[64], kl = 0;
    log_softmax_d(a, n, la);
    log_softmax_d(b, n, lb);
    for (int i = 0; i < n; i++)
        if (la[i] > -16)
            kl += exp(la[i]) * (la[i] - lb[i]);
    return kl;
}

static void test_encoding(void)
{
    const float x[7] = { 1.5f, -2.25f, 4.0f, 0.0f, -30.0f, 3.99f, 2.0f };   /* odd vocab: one pad entry */
    uint16_t row[KLD_NV(7)];
    memset(row, 0xab, sizeof row);
    double nll = kld_base_row(7, x, row, 2);
    double l[7];
    log_softmax_d(x, 7, l);
    float d[2];
    memcpy(d, row, sizeof d);
    const float min_logit = 4.0f - 16;   /* -30 is clamped to max - 16 */
    CHECK(fabs(d[0] - 16.0 / 65535) < 1e-9, "scale %.9g", d[0]);
    CHECK(fabs(d[1] - (min_logit - 4.0 + l[2])) < 1e-5, "min log-prob %.7g", d[1]);
    CHECK(fabs(nll + l[2]) < 1e-5, "nll %.7g vs %.7g", nll, -l[2]);
    for (int i = 0; i < 7; i++) {
        int want = x[i] > min_logit ? (int)lrint((x[i] - min_logit) / (16.0 / 65535)) : 0;
        CHECK(abs((int)row[4 + i] - want) <= 1, "entry %d: %u vs %d", i, row[4 + i], want);
        double back = d[0] * row[4 + i] + d[1];
        CHECK(x[i] <= min_logit || fabs(back - l[i]) < 2e-4, "entry %d decodes to %.6g, log p %.6g", i, back, l[i]);
    }
    CHECK(row[4 + 7] == 0, "pad entry %u", row[4 + 7]);
    const float flat[4] = { 2, 2, 2, 2 };   /* scale 0: every entry 0, log p = min log-prob */
    uint16_t frow[KLD_NV(4)];
    kld_base_row(4, flat, frow, 0);
    memcpy(d, frow, sizeof d);
    CHECK(d[0] == 0 && fabs(d[1] + log(4.0)) < 1e-6 && frow[4] == 0 && frow[7] == 0, "flat row");
}

static void test_kl(void)
{
    const int n = 12;
    float a[12], b[12];
    for (int i = 0; i < n; i++) {
        a[i] = (float)(2.0 * sin(1.3 * i) + 0.2 * i);
        b[i] = a[i] + (float)(0.35 * cos(2.1 * i));
    }
    a[5] = -40.0f;   /* far below: past the cutoff in the base */
    uint16_t base[KLD_NV(12)];
    kld_base_row(n, a, base, 3);
    kld_acc acc = { 0 };
    float pd;
    double kl = kld_row(n, b, base, 3, &acc, &pd);
    double want = kl_d(a, b, n);
    CHECK(want > 0.02 && fabs(kl - want) < 5e-4, "KL %.6g vs %.6g", kl, want);
    double la[12], lb[12];
    log_softmax_d(a, n, la);
    log_softmax_d(b, n, lb);
    CHECK(fabs(pd - (exp(lb[3]) - exp(la[3]))) < 1e-4, "p diff %.6g", pd);
    CHECK(fabs(acc.sum_nll + lb[3]) < 1e-5 && fabs(acc.sum_nll_base + la[3]) < 2e-4, "nll sums");
    int ia = 0, ib = 0;
    for (int i = 1; i < n; i++) {
        ia = a[i] > a[ia] ? i : ia;
        ib = b[i] > b[ib] ? i : ib;
    }
    CHECK(acc.n_same_top == (size_t)(ia == ib) && acc.count == 1, "same top %zu (argmax %d vs %d)", acc.n_same_top,
          ia, ib);

    kld_acc self = { 0 };   /* a row against its own base: only the uint16 rounding (half a step, 16/65535/2) */
    double k0 = kld_row(n, a, base, 3, &self, &pd);
    CHECK(fabs(k0) < 1.3e-4 && self.n_same_top == 1, "self KL %.3g", k0);
}

static void test_summary(void)
{
    enum { N = 300, V = 16 };
    float *kv = malloc(N * sizeof(float)), *pv = malloc(N * sizeof(float));
    kld_acc acc = { 0 };
    kld_summary s;
    for (int r = 0; r < N; r++) {
        float a[V], b[V];
        for (int i = 0; i < V; i++) {
            a[i] = (float)sin(0.7 * i + r);
            b[i] = a[i] + (float)(0.1 * cos(1.9 * i + 0.3 * r));
        }
        uint16_t base[KLD_NV(V)];
        kld_base_row(V, a, base, r % V);
        kv[r] = (float)kld_row(V, b, base, r % V, &acc, &pv[r]);
        if (r == 98)
            CHECK(kld_summarize(&acc, kv, pv, r + 1, &s) == -1, "summary under 100 rows");
    }
    double sum = 0;
    for (int r = 0; r < N; r++)
        sum += kv[r];
    CHECK(kld_summarize(&acc, kv, pv, N, &s) == 0, "summary");
    CHECK(fabs(s.kld - sum / N) < 1e-9 && s.kld > 0, "mean KL %.6g vs %.6g", s.kld, sum / N);
    CHECK(s.kld_min <= s.kld_median && s.kld_median <= s.kld_p99 && s.kld_p99 <= s.kld_max, "KL order");
    for (int r = 1; r < N; r++)
        CHECK(kv[r - 1] <= kv[r] && pv[r - 1] <= pv[r], "sorted at %d", r);
    double p = 0.99 * (N - 1);
    int ip = (int)p;
    double want99 = (1 - (p - ip)) * kv[ip] + (p - ip) * kv[ip + 1];
    CHECK(fabs(s.kld_p99 - want99) < 1e-6, "p99 %.6g vs %.6g", s.kld_p99, want99);
    CHECK(s.count == N && s.same_top >= 0 && s.same_top <= 1, "same top %.3f", s.same_top);
    double m, u;
    kld_mean_unc(10.0, 30.0, 20, &m, &u);   /* mean 0.5, var 1.5 - 0.25 = 1.25 */
    CHECK(fabs(m - 0.5) < 1e-12 && fabs(u - sqrt(1.25 / 19)) < 1e-12, "mean %.6g unc %.6g", m, u);
    free(kv);
    free(pv);
}

int main(void)
{
    test_encoding();
    test_kl();
    test_summary();
    if (fails) {
        printf("test_kld_math: %d FAILED\n", fails);
        return 1;
    }
    printf("test_kld_math: all passed\n");
    return 0;
}
