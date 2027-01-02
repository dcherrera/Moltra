/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file kld_math.c
 * @brief llama-perplexity's KL-divergence arithmetic, line for line (see kld_math.h). Each function names the
 *        perplexity.cpp function it follows; the float / double types of every step are kept.
 * @status complete
 * @issues None
 * @todo None
 */
#include "kld_math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* One KL term: p_base * (log p_base - log q), log q = logit - m (m = max logit + log-sum-exp), in llama.cpp's
 * evaluation order. */
#if defined(KLD_RED) && KLD_RED == 1   /* red: the term's sign flipped */
#define KLD_TERM(p_base, lp_base, logit, m) ((p_base) * ((logit) - (m) - (lp_base)))
#else
#define KLD_TERM(p_base, lp_base, logit, m) ((p_base) * ((lp_base) - (logit) + (m)))
#endif

/* perplexity.cpp nearest_int. */
static inline int nearest_int(float fval)
{
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

/* perplexity.cpp log_softmax(n_vocab, logits, log_prob, tok). */
double kld_base_row(int n_vocab, const float *logits, uint16_t *log_prob, int tok)
{
    float max_logit = logits[0];
    float min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        max_logit = max_logit < logits[i] ? logits[i] : max_logit;
        min_logit = logits[i] < min_logit ? logits[i] : min_logit;
    }
    min_logit = min_logit < max_logit - 16 ? max_logit - 16 : min_logit;
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i)
        sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit) / 65535.f;
    const float d[2] = { scale, min_log_prob };
    memcpy(log_prob, d, sizeof d);   /* 2 floats: the row's first 4 uint16 */
    log_prob += 4;
    if (scale) {
        const float inv_scale = 1 / scale;
        for (int i = 0; i < n_vocab; ++i)
            log_prob[i] = logits[i] > min_logit ? (uint16_t)nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
    } else {
        memset(log_prob, 0, (size_t)n_vocab * sizeof(uint16_t));
    }
    if (n_vocab & 1)
        log_prob[n_vocab] = 0;   /* the row's padding entry (llama.cpp leaves its vector's zero) */
    return max_logit + log_sum_exp - logits[tok];
}

/* perplexity.cpp log_softmax(n_vocab, logits, base_log_prob, tok, kld). */
double kld_row(int n_vocab, const float *logits, const uint16_t *base_log_prob, int tok, kld_acc *acc,
               float *p_diff_out)
{
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i)
        sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);
    float d[2];
    memcpy(d, base_log_prob, sizeof d);
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    acc->sum_nll += nll;
    acc->sum_nll2 += nll * nll;

    const float nll_base = -(scale * base_log_prob[tok] + min_log_prob);
    acc->sum_nll_base += nll_base;
    acc->sum_nll_base2 += nll_base * nll_base;

    acc->sum_nll_nll_base += nll * nll_base;

    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale * base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += KLD_TERM(p_base, p_log_base, logits[i], max_logit);
        }
    }
    acc->sum_kld += sum;
    acc->sum_kld2 += sum * sum;
    ++acc->count;
    if (imax == imax_base)
        ++acc->n_same_top;

    const float p_base = expf(-nll_base);
    const float p = expf(-nll);
    const float p_diff = p - p_base;
    acc->sum_p_diff += p_diff;
    const double p_diff2 = p_diff * p_diff;
    acc->sum_p_diff2 += p_diff2;
    acc->sum_p_diff4 += p_diff2 * p_diff2;
    acc->max_p_diff = acc->max_p_diff < fabsf(p_diff) ? fabsf(p_diff) : acc->max_p_diff;
    if (p_diff_out)
        *p_diff_out = p_diff;
    return sum;
}

/* kl_divergence's mean_and_uncertainty. */
void kld_mean_unc(double sum, double sum2, size_t count, double *mean, double *unc)
{
    if (count < 1) {
        *mean = *unc = 0.;
        return;
    }
    double f = sum / count;
    double df = sum2 / count - f * f;
    *mean = f;
    *unc = df > 0 && count > 10 ? sqrt(df / (count - 1)) : 0.;
}

/* kl_divergence's covariance. */
static double covariance(double suma, double sumb, double sumab, size_t count)
{
    if (count < 10)
        return 0.0;
    double var = sumab / count - (suma / count) * (sumb / count);
    var /= count - 1;
    return var;
}

static int cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y;
}

/* kl_divergence's percentile (sorted values). */
static float percentile(const float *values, size_t n, float fraction)
{
    if (fraction <= 0)
        return values[0];
    if (fraction >= 1)
        return values[n - 1];
    float p = fraction * (float)(n - 1);
    size_t ip = (size_t)p;
    p -= ip;
    return (1 - p) * values[ip] + p * values[ip + 1 < n - 1 ? ip + 1 : n - 1];
}

static float median(const float *v, size_t n)
{
    return n % 2 == 0 ? 0.5f * (v[n / 2] + v[n / 2 - 1]) : v[n / 2];
}

int kld_summarize(const kld_acc *a, float *kld_values, float *p_diff_values, size_t n, kld_summary *s)
{
    memset(s, 0, sizeof *s);
    s->count = a->count;
    if (a->count < 100 || n == 0)
        return -1;
    qsort(kld_values, n, sizeof(float), cmp_float);
    qsort(p_diff_values, n, sizeof(float), cmp_float);

    double lp, lp_unc, lb, lb_unc;
    kld_mean_unc(a->sum_nll, a->sum_nll2, a->count, &lp, &lp_unc);
    kld_mean_unc(a->sum_nll_base, a->sum_nll_base2, a->count, &lb, &lb_unc);
    s->ppl = exp(lp);
    s->ppl_unc = s->ppl * lp_unc;
    s->ppl_base = exp(lb);
    s->ppl_base_unc = s->ppl_base * lb_unc;
    const double cov = covariance(a->sum_nll, a->sum_nll_base, a->sum_nll_nll_base, a->count);
    s->cor = cov / (lp_unc * lb_unc);
    s->ln_ratio = lp - lb;
    s->ln_ratio_unc = sqrt(lp_unc * lp_unc + lb_unc * lb_unc - 2.0 * cov);
    s->ratio = exp(s->ln_ratio);
    s->ratio_unc = s->ratio * s->ln_ratio_unc;
    const double ppl_cov = s->ppl * s->ppl_base * cov;
    s->diff = s->ppl - s->ppl_base;
    s->diff_unc = sqrt(s->ppl_unc * s->ppl_unc + s->ppl_base_unc * s->ppl_base_unc - 2.0 * ppl_cov);

    kld_mean_unc(a->sum_kld, a->sum_kld2, a->count, &s->kld, &s->kld_unc);
    s->kld_max = kld_values[n - 1];
    s->kld_p999 = percentile(kld_values, n, 0.999f);
    s->kld_p99 = percentile(kld_values, n, 0.990f);
    s->kld_p95 = percentile(kld_values, n, 0.950f);
    s->kld_p90 = percentile(kld_values, n, 0.900f);
    s->kld_median = median(kld_values, n);
    s->kld_p10 = percentile(kld_values, n, 0.100f);
    s->kld_p05 = percentile(kld_values, n, 0.050f);
    s->kld_p01 = percentile(kld_values, n, 0.010f);
    s->kld_p001 = percentile(kld_values, n, 0.001f);
    s->kld_min = kld_values[0];

    double mse, mse_unc;
    kld_mean_unc(a->sum_p_diff, a->sum_p_diff2, a->count, &s->p_diff, &s->p_diff_unc);
    kld_mean_unc(a->sum_p_diff2, a->sum_p_diff4, a->count, &mse, &mse_unc);
    s->p_rms = sqrt(mse);
    s->p_rms_unc = 0.5 / s->p_rms * mse_unc;
    s->same_top = 1.0 * a->n_same_top / a->count;
    s->same_top_unc = sqrt(s->same_top * (1.0 - s->same_top) / (a->count - 1));
    return 0;
}

void kld_print(FILE *f, const kld_summary *s, const float *pd, size_t n)
{
    fprintf(f, "====== Perplexity statistics ======\n");
    fprintf(f, "Mean PPL(Q)                   : %10.6lf ± %10.6lf\n", s->ppl, s->ppl_unc);
    fprintf(f, "Mean PPL(base)                : %10.6lf ± %10.6lf\n", s->ppl_base, s->ppl_base_unc);
    fprintf(f, "Cor(ln(PPL(Q)), ln(PPL(base))): %6.2lf%%\n", 100.0 * s->cor);
    fprintf(f, "Mean ln(PPL(Q)/PPL(base))     : %10.6lf ± %10.6lf\n", s->ln_ratio, s->ln_ratio_unc);
    fprintf(f, "Mean PPL(Q)/PPL(base)         : %10.6lf ± %10.6lf\n", s->ratio, s->ratio_unc);
    fprintf(f, "Mean PPL(Q)-PPL(base)         : %10.6lf ± %10.6lf\n", s->diff, s->diff_unc);
    fprintf(f, "\n====== KL divergence statistics ======\n");
    fprintf(f, "Mean    KLD: %10.6lf ± %10.6lf\n", s->kld, s->kld_unc);
    fprintf(f, "Maximum KLD: %10.6f\n", s->kld_max);
    fprintf(f, "99.9%%   KLD: %10.6f\n", s->kld_p999);
    fprintf(f, "99.0%%   KLD: %10.6f\n", s->kld_p99);
    fprintf(f, "95.0%%   KLD: %10.6f\n", s->kld_p95);
    fprintf(f, "90.0%%   KLD: %10.6f\n", s->kld_p90);
    fprintf(f, "Median  KLD: %10.6f\n", s->kld_median);
    fprintf(f, "10.0%%   KLD: %10.6f\n", s->kld_p10);
    fprintf(f, " 5.0%%   KLD: %10.6f\n", s->kld_p05);
    fprintf(f, " 1.0%%   KLD: %10.6f\n", s->kld_p01);
    fprintf(f, " 0.1%%   KLD: %10.6f\n", s->kld_p001);
    fprintf(f, "Minimum KLD: %10.6f\n", s->kld_min);
    fprintf(f, "\n====== Token probability statistics ======\n");
    fprintf(f, "Mean    Δp: %6.3lf ± %5.3lf %%\n", 100.0 * s->p_diff, 100.0 * s->p_diff_unc);
    fprintf(f, "Maximum Δp: %6.3lf%%\n", 100.0 * pd[n - 1]);
    static const float q[] = { 0.999f, 0.990f, 0.950f, 0.900f, 0.750f };
    static const char *const qn[] = { "99.9%", "99.0%", "95.0%", "90.0%", "75.0%" };
    for (int i = 0; i < 5; i++)
        fprintf(f, "%s   Δp: %6.3lf%%\n", qn[i], 100.0 * percentile(pd, n, q[i]));
    fprintf(f, "Median  Δp: %6.3lf%%\n", 100.0 * median(pd, n));
    static const float lq[] = { 0.250f, 0.100f, 0.050f, 0.010f, 0.001f };
    static const char *const lqn[] = { "25.0%", "10.0%", " 5.0%", " 1.0%", " 0.1%" };
    for (int i = 0; i < 5; i++)
        fprintf(f, "%s   Δp: %6.3lf%%\n", lqn[i], 100.0 * percentile(pd, n, lq[i]));
    fprintf(f, "Minimum Δp: %6.3lf%%\n", 100.0 * pd[0]);
    fprintf(f, "RMS Δp    : %6.3lf ± %5.3lf %%\n", 100.0 * s->p_rms, 100.0 * s->p_rms_unc);
    fprintf(f, "Same top p: %6.3lf ± %5.3lf %%\n", 100.0 * s->same_top, 100.0 * s->same_top_unc);
}
