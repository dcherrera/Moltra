/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cpu_internal.h
 * @brief  CPU vocoder ops implemented in vocoder_ops_cpu_dsp.c (norms, LSTM, attention,
 *         resampling, harmonic source, STFT pair), wired into the table by vocoder_ops_cpu.c.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_VOCODER_OPS_CPU_INTERNAL_H
#define PN_MODELS_VOCODER_OPS_CPU_INTERNAL_H

#include "vocoder_ops.h"

void pn_voc_cpu_instance_norm(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                              const pn_vbuf *beta, pn_vbuf *y);
void pn_voc_cpu_layer_norm_cf(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                              const pn_vbuf *beta, pn_vbuf *y);
void pn_voc_cpu_layer_norm_cl(const pn_voc_norm *p, const pn_vbuf *x, const pn_vbuf *gamma,
                              const pn_vbuf *beta, pn_vbuf *y);
void pn_voc_cpu_group_norm(const pn_voc_norm *p, int groups, const pn_vbuf *x, const pn_vbuf *gamma,
                           const pn_vbuf *beta, pn_vbuf *y);
void pn_voc_cpu_lstm_seq(int t, int hidden, int reverse, const pn_vbuf *gates_x, const pn_vbuf *w_hh,
                         pn_vbuf *y, int out_row);
void pn_voc_cpu_attn(const pn_voc_attn *p, const pn_vbuf *q, const pn_vbuf *k, const pn_vbuf *v,
                     const pn_vbuf *bias, pn_vbuf *out);
void pn_voc_cpu_transpose(int batch, int rows, int cols, const pn_vbuf *x, pn_vbuf *y);
void pn_voc_cpu_upsample_nearest(int rows, int t_in, int factor, const pn_vbuf *x, pn_vbuf *y);
void pn_voc_cpu_interp_linear(int rows, int t_in, int t_out, const pn_vbuf *x, pn_vbuf *y);
void pn_voc_cpu_pad_reflect(int rows, int t, int left, int right, const pn_vbuf *x, pn_vbuf *y);
void pn_voc_cpu_concat_rows(int batch, int rows1, int rows2, int t, const pn_vbuf *x1,
                            const pn_vbuf *x2, pn_vbuf *y);
void pn_voc_cpu_sinegen(const pn_voc_sinegen *p, const pn_vbuf *f0, const pn_vbuf *phases,
                        const pn_vbuf *noise, const pn_vbuf *merge_w, float merge_b, pn_vbuf *out,
                        pn_vbuf *uv);
void pn_voc_cpu_stft_mag_phase(int batch, int n_fft, int hop, int t, const pn_vbuf *x, pn_vbuf *mag,
                               pn_vbuf *phase);
void pn_voc_cpu_istft_head(const pn_voc_istft *p, const pn_vbuf *x, pn_vbuf *y);
void pn_voc_cpu_rms_norm(int rows, int dim, float eps, const pn_vbuf *x, const pn_vbuf *w, pn_vbuf *y);
void pn_voc_cpu_rope_neox(int rows, int heads, int dim, int pos0, float theta, pn_vbuf *x);
void pn_voc_cpu_gather_rows(int rows, int dim, const pn_vbuf *table, const int *ids, int accumulate, pn_vbuf *y);

#endif /* PN_MODELS_VOCODER_OPS_CPU_INTERNAL_H */
