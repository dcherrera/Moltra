/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   vocoder_ops_cuda_dsp.c
 * @brief  The CUDA vocoder table's LSTM, attention, layout ops, harmonic source and STFT
 *         heads (vocoder_ops_cuda.h).
 * @status complete
 * @issues interp_linear, attention other than self-attention at head dim 64 without a bias, and
 *         the sinegen uv output set the error.
 * @todo   None
 */
#ifdef USE_CUDA

#include <float.h>
#include <math.h>
#include <stdlib.h>

#include "vocoder_ops_cuda_internal.h"

#ifndef VC_RED
#define VC_RED 0   /* red mutations for tests/test_vocoder_ops_cuda.c */
#endif
#define VC_PI 3.14159265358979323846

void vc_lstm_seq(int t, int hidden, int reverse, const pn_vbuf *gates_x, const pn_vbuf *w_hh,
                 pn_vbuf *y, int out_row)
{
    size_t G = 4 * (size_t)hidden;
    pn_vbuf rows = { y ? y->ptr + (size_t)out_row * t : NULL, (size_t)hidden * t };
    fc_buffer *vg = vc_view(gates_x, G * t, "lstm_seq gates");
    fc_buffer *vw = vc_view(w_hh, G * hidden, "lstm_seq w_hh");
    fc_buffer *vy = vc_view(&rows, (size_t)hidden * t, "lstm_seq y");
#if VC_RED == 1
    fc_lstm_shape s = { t, hidden, 1, 0, t, 1, t, 1, 0 };   /* red: reverse dropped */
#else
    fc_lstm_shape s = { t, hidden, 1, 0, t, 1, t, 1, reverse ? 1 : 0 };
#endif
    if (vg && vw && vy)
        vc_rc(fc_lstm_seq_ctx(vc_g.fc, vg, vw, NULL, vy, &s), "lstm_seq");
    vc_put(vg); vc_put(vw); vc_put(vy);
}

void vc_attn(const pn_voc_attn *p, const pn_vbuf *q, const pn_vbuf *k, const pn_vbuf *v,
             const pn_vbuf *bias, pn_vbuf *out)
{
    if ((bias && bias->ptr) || p->t_q != p->t_k || p->dim != 64) {   /* a mask, cross or other head dims */
        int ld = p->heads * p->dim, bad = 0;
        fc_buffer *vq = vc_view(q, (size_t)p->t_q * ld, "attn q"), *vk = vc_view(k, (size_t)p->t_k * ld, "attn k");
        fc_buffer *vv = vc_view(v, (size_t)p->t_k * ld, "attn v"), *vo = vc_view(out, (size_t)p->t_q * ld, "attn out");
        fc_buffer *vb = vc_view_opt(bias, (size_t)p->heads * p->t_q * p->t_k, "attn bias", &bad);
#if VC_RED == 7
        vc_put(vb);   /* red: the bias dropped */
        vb = NULL;
#endif
        if (vq && vk && vv && vo && !bad)
            vc_rc(fc_voc_attn_bias_ctx(vc_g.fc, vq, vk, vv, vb, vo, p->heads, p->t_q, p->t_k, p->dim, p->scale),
                  "attn bias");
        vc_put(vq); vc_put(vk); vc_put(vv); vc_put(vo); vc_put(vb);
        return;
    }
    if (vc_g.cu_t != p->t_q) {   /* one window over the whole sequence */
        int cu[2] = { 0, p->t_q };
        if (!vc_g.cu)
            vc_g.cu = fc_buffer_alloc_ctx(vc_g.fc, sizeof(cu));
        if (!vc_g.cu) {
            vc_fail("attn: device out of memory");
            return;
        }
        fc_buffer_from_cpu_n(vc_g.cu, cu, sizeof(cu));
        vc_g.cu_t = p->t_q;
    }
    int ld = p->heads * p->dim;
    fc_buffer *vq = vc_view(q, (size_t)p->t_q * ld, "attn q");
    fc_buffer *vk = vc_view(k, (size_t)p->t_k * ld, "attn k");
    fc_buffer *vv = vc_view(v, (size_t)p->t_k * ld, "attn v");
    fc_buffer *vo = vc_view(out, (size_t)p->t_q * ld, "attn out");
    if (vq && vk && vv && vo)
        vc_rc(fc_attn_window_bidir_ctx(vc_g.fc, vq, vk, vv, vo, ld, ld, vc_g.cu, 1, p->heads,
                                       p->scale), "attn");
    vc_put(vq); vc_put(vk); vc_put(vv); vc_put(vo);
}

void vc_transpose(int batch, int rows, int cols, const pn_vbuf *x, pn_vbuf *y)
{
    size_t n = (size_t)batch * rows * cols;
    fc_buffer *vx = vc_view(x, n, "transpose x"), *vy = vc_view(y, n, "transpose y");
    if (vx && vy)
        vc_rc(fc_voc_transpose_ctx(vc_g.fc, vx, vy, batch, rows, cols), "transpose");
    vc_put(vx); vc_put(vy);
}

void vc_upsample_nearest(int rows, int t_in, int factor, const pn_vbuf *x, pn_vbuf *y)
{
    fc_buffer *vx = vc_view(x, (size_t)rows * t_in, "upsample_nearest x");
    fc_buffer *vy = vc_view(y, (size_t)rows * t_in * factor, "upsample_nearest y");
    if (vx && vy)
        vc_rc(fc_voc_upsample_nearest_ctx(vc_g.fc, vx, vy, rows, t_in, factor), "upsample_nearest");
    vc_put(vx); vc_put(vy);
}

void vc_interp_linear(int rows, int t_in, int t_out, const pn_vbuf *x, pn_vbuf *y)
{
    (void)rows; (void)t_in; (void)t_out; (void)x; (void)y;
    vc_fail("interp_linear is not on the die yet");
}

void vc_pad_reflect(int rows, int t, int left, int right, const pn_vbuf *x, pn_vbuf *y)
{
    fc_buffer *vx = vc_view(x, (size_t)rows * t, "pad_reflect x");
    fc_buffer *vy = vc_view(y, (size_t)rows * (t + left + right), "pad_reflect y");
    if (vx && vy)
        vc_rc(fc_voc_pad_reflect_ctx(vc_g.fc, vx, vy, rows, t, left, right), "pad_reflect");
    vc_put(vx); vc_put(vy);
}

void vc_concat_rows(int batch, int rows1, int rows2, int t, const pn_vbuf *x1, const pn_vbuf *x2,
                    pn_vbuf *y)
{
    size_t n1 = (size_t)rows1 * t, n2 = (size_t)rows2 * t;
#if VC_RED == 2
    const pn_vbuf *sw = x1; x1 = x2; x2 = sw;   /* red: order swapped */
    size_t sn = n1; n1 = n2; n2 = sn;
#endif
    fc_buffer *v1 = vc_view(x1, batch * n1, "concat_rows x1");
    fc_buffer *v2 = vc_view(x2, batch * n2, "concat_rows x2");
    fc_buffer *vy = vc_view(y, batch * (n1 + n2), "concat_rows y");
    if (v1 && v2 && vy)
        for (int b = 0; b < batch; b++) {
            size_t o = (size_t)b * (n1 + n2) * sizeof(float);
            fc_buffer_copy_d2d_ctx(vc_g.fc, vy, o, v1, (size_t)b * n1 * sizeof(float),
                                   n1 * sizeof(float));
            fc_buffer_copy_d2d_ctx(vc_g.fc, vy, o + n1 * sizeof(float), v2,
                                   (size_t)b * n2 * sizeof(float), n2 * sizeof(float));
        }
    vc_put(v1); vc_put(v2); vc_put(vy);
}

/* HiFT start phases: radians [harmonics] (entry 0 unused) -> turns on the die (entry 0 = 0). */
static fc_buffer *phase_turns(const pn_vbuf *phases, int harmonics)
{
    fc_buffer *v = vc_view(phases, (size_t)harmonics, "sinegen phases");
    float *h = malloc(sizeof(float) * (size_t)harmonics);
    fc_buffer *turns = NULL;
    if (v && h) {
        fc_sync_ctx(vc_g.fc);
        fc_buffer_to_cpu_n(v, h, sizeof(float) * (size_t)harmonics);
        h[0] = 0.0f;
        for (int i = 1; i < harmonics; i++)
            h[i] = (float)((double)h[i] / (2.0 * VC_PI));
        turns = fc_buffer_alloc_ctx(vc_g.fc, sizeof(float) * (size_t)harmonics);
        if (turns)
            fc_buffer_from_cpu_n(turns, h, sizeof(float) * (size_t)harmonics);
        else
            vc_fail("sinegen phases: device out of memory");
    }
    vc_put(v);
    free(h);
    return turns;
}

void vc_sinegen(const pn_voc_sinegen *p, const pn_vbuf *f0, const pn_vbuf *phases,
                const pn_vbuf *noise, const pn_vbuf *merge_w, float merge_b, pn_vbuf *out,
                pn_vbuf *uv)
{
    if (uv && uv->ptr) {
        vc_fail("sinegen's uv output is not on the die yet");
        return;
    }
    size_t samples = (size_t)p->frames * p->upsample;
    fc_sinegen_params sp = { p->frames, p->upsample, p->harmonics,
                             p->mode == PN_VOC_SINEGEN_HIFT ? FC_SINEGEN_HIFT : FC_SINEGEN_KOKORO,
                             p->sample_rate, p->sine_amp, p->noise_std, p->voiced_threshold,
                             merge_b };
    int bad = 0;
    fc_buffer *vf = vc_view(f0, (size_t)p->frames, "sinegen f0");
    fc_buffer *vn = vc_view_opt(noise, (size_t)p->harmonics * samples, "sinegen noise", &bad);
    fc_buffer *vw = vc_view(merge_w, (size_t)p->harmonics, "sinegen merge_w");
    fc_buffer *vo = vc_view(out, samples, "sinegen out");
    fc_buffer *ph = NULL;
    if (p->mode == PN_VOC_SINEGEN_HIFT && phases && phases->ptr && !(ph = phase_turns(phases, p->harmonics)))
        bad = 1;
    fc_buffer *sc = vc_scratch(0, (fc_sinegen_scratch_bytes(&sp) + 3) / 4);
    if (vf && vw && vo && sc && !bad)
        vc_rc(fc_sinegen_ctx(vc_g.fc, vf, ph, vn, vw, vo, sc, &sp), "sinegen");
    vc_put(vf); vc_put(vn); vc_put(vw); vc_put(vo);
    fc_buffer_free(ph);
}

void vc_stft_mag_phase(int batch, int n_fft, int hop, int t, const pn_vbuf *x, pn_vbuf *mag,
                       pn_vbuf *phase)
{
    size_t frames = (size_t)t / hop + 1, nb = (size_t)n_fft / 2 + 1, per = nb * frames;
    fc_buffer *vx = vc_view(x, (size_t)batch * t, "stft x");
    fc_buffer *vm = vc_view(mag, batch * per, "stft mag"), *vp = vc_view(phase, batch * per, "stft phase");
    fc_buffer *win = vc_hann(n_fft), *sc = vc_scratch(1, 2 * batch * per);
    fc_stft_shape s = { batch, t, n_fft, hop, FC_STFT_MAG_PHASE };
    if (vx && vm && vp && win && sc) {
        vc_rc(fc_stft_small_ctx(vc_g.fc, vx, win, sc, &s), "stft_mag_phase");
        for (int b = 0; b < batch; b++) {
            size_t src = (size_t)b * 2 * per * sizeof(float), dst = (size_t)b * per * sizeof(float);
#if VC_RED == 3
            fc_buffer *sw = vm; vm = vp; vp = sw;   /* red: magnitude and phase swapped */
#endif
            fc_buffer_copy_d2d_ctx(vc_g.fc, vm, dst, sc, src, per * sizeof(float));
            fc_buffer_copy_d2d_ctx(vc_g.fc, vp, dst, sc, src + per * sizeof(float), per * sizeof(float));
        }
    }
    vc_put(vx); vc_put(vm); vc_put(vp);
}

void vc_istft_head(const pn_voc_istft *p, const pn_vbuf *x, pn_vbuf *y)
{
    size_t nb = (size_t)p->n_fft / 2 + 1;
    size_t len = (size_t)p->hop * (p->frames - 1);
    fc_istft_shape s = { p->batch, p->frames, p->n_fft, p->hop,
                         p->mag_max > 0.0f ? p->mag_max : FLT_MAX, p->out_limit };
    fc_buffer *vx = vc_view(x, (size_t)p->batch * 2 * nb * p->frames, "istft x");
    fc_buffer *vy = vc_view(y, (size_t)p->batch * len, "istft y");
    fc_buffer *win = vc_hann(p->n_fft), *sc = vc_scratch(0, (fc_istft_scratch_bytes(&s) + 3) / 4);
    if (vx && vy && win && sc)
        vc_rc(fc_istft_small_ctx(vc_g.fc, vx, win, vy, sc, &s), "istft_head");
    vc_put(vx); vc_put(vy);
}

#endif /* USE_CUDA */
