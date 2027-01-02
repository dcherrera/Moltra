/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file kld_math.h
 * @brief llama-perplexity's KL-divergence arithmetic (tools/perplexity/perplexity.cpp, llama.cpp b10240 =
 *        0b14b87d7), in C with the same float / double types, so a K80 run's numbers read like a CPU run's.
 *
 * A base row is llama.cpp's compressed log-probs: 2 floats (scale, min log-prob: the first 4 uint16), then n_vocab
 * uint16 (KLD_NV uint16 a row, n_vocab rounded up to even). A base file is "_logits_", u32 n_ctx, i32 n_vocab,
 * i32 n_chunk, n_ctx * n_chunk i32 tokens, then per chunk (n_ctx - 1 - n_ctx/2) base rows: the rows of positions
 * n_ctx/2 .. n_ctx - 2, each scoring the next token. llama-perplexity --kl-divergence reads it as written here.
 *
 * Built without -ffast-math and without FP contraction (the Makefile rule), like llama.cpp's CPU build.
 *
 * @status complete
 * @issues None
 * @todo None
 */
#ifndef PN_KLD_MATH_H
#define PN_KLD_MATH_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/** uint16 per base row. */
#define KLD_NV(n_vocab) (2 * (((n_vocab) + 1) / 2) + 4)
/** Bytes before the tokens in a base file. */
#define KLD_HEADER_BYTES 20

/** llama.cpp's kl_divergence_result: the running sums. */
typedef struct {
    double sum_nll, sum_nll2, sum_nll_base, sum_nll_base2, sum_nll_nll_base;
    double sum_kld, sum_kld2, sum_p_diff, sum_p_diff2, sum_p_diff4;
    float max_p_diff;
    size_t n_same_top, count;
} kld_acc;

/** The summary llama-perplexity prints after the last chunk. */
typedef struct {
    double ppl, ppl_unc, ppl_base, ppl_base_unc, cor, ln_ratio, ln_ratio_unc, ratio, ratio_unc, diff, diff_unc;
    double kld, kld_unc, p_diff, p_diff_unc, p_rms, p_rms_unc, same_top, same_top_unc;
    float kld_max, kld_p999, kld_p99, kld_p95, kld_p90, kld_median, kld_p10, kld_p05, kld_p01, kld_p001, kld_min;
    size_t count;
} kld_summary;

/**
 * One base row from a logits row (llama.cpp's log_softmax(n_vocab, logits, log_prob, tok)): writes KLD_NV(n_vocab)
 * uint16 to log_prob and returns the row's NLL of tok.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
double kld_base_row(int n_vocab, const float *logits, uint16_t *log_prob, int tok);

/**
 * One logits row against its base row (llama.cpp's log_softmax(n_vocab, logits, base_log_prob, tok, kld)): adds
 * to acc, returns the row's KL(base || this), *p_diff = p(tok) - p_base(tok).
 *
 * Thread-safe: yes (own acc)  Reentrant: yes  Signal-safe: no
 */
double kld_row(int n_vocab, const float *logits, const uint16_t *base_log_prob, int tok, kld_acc *acc,
               float *p_diff);

/**
 * The summary of acc and the n per-row values (both arrays sorted in place), as llama-perplexity computes it.
 * 0, or -1 when count < 100 (llama.cpp prints no statistics then).
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
int kld_summarize(const kld_acc *acc, float *kld_values, float *p_diff_values, size_t n, kld_summary *out);

/**
 * llama-perplexity's statistics block ("====== Perplexity statistics ======" on), the same lines and formats, so
 * a parser of its output reads this.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: no
 */
void kld_print(FILE *f, const kld_summary *s, const float *p_diff_sorted, size_t n);

/**
 * llama.cpp's running mean and its uncertainty of a sum and a sum of squares over count values.
 *
 * Thread-safe: yes  Reentrant: yes  Signal-safe: yes
 */
void kld_mean_unc(double sum, double sum2, size_t count, double *mean, double *unc);

#endif /* PN_KLD_MATH_H */
