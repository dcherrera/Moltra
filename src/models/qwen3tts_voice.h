/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_voice.h
 * @brief  Qwen3-TTS speaker encoder (ECAPA-TDNN): 24 kHz audio -> 128-bin log-mel -> one x-vector (2048).
 * @status complete
 * @issues None
 * @todo   None
 *
 * Mel (reference `mel_spectrogram`): reflect pad (n_fft - hop) / 2 = 384 each side, STFT n_fft 1024 hop 256,
 * periodic Hann 1024, not centred; magnitude sqrt(re^2 + im^2 + 1e-9); Slaney mel 128 bins 0-12000 Hz (Slaney
 * norm); log(max(x, 1e-5)). ECAPA: every conv is "same" with reflect padding then ReLU; blocks 1-3 are SE-Res2Net
 * (scale 8, kernel 3, dilations 2 / 3 / 4) with a residual; MFA concatenates blocks 1-3; attentive statistics
 * pooling (softmax over time, eps 1e-12) gives mean ++ std; fc -> the x-vector. The convs run on the op table;
 * the pooling statistics (once per voice, a few thousand numbers) on the host.
 */
#ifndef PN_MODELS_QWEN3TTS_VOICE_H
#define PN_MODELS_QWEN3TTS_VOICE_H

#include <stddef.h>

#include "vocoder_ops.h"

#define Q3V_SE_BLOCKS 3
#define Q3V_SCALE 8

typedef struct { pn_vbuf w, b; } q3v_conv;   /* conv weight [out][in][k] + bias */

typedef struct {
    q3v_conv tdnn1, tdnn2;            /* 1x1 */
    q3v_conv res[Q3V_SCALE - 1];      /* [c/8][c/8][k] */
    q3v_conv se1, se2;                /* [se][c][1], [c][se][1] */
    int kernel, dilation;
} q3v_se_block;

typedef struct {
    int n_mels, channels, se_channels, mfa_channels, att_channels, dim;   /* 128, 512, 128, 1536, 128, 2048 */
    int k0;                           /* blocks.0 kernel (5) */
    q3v_conv b0;                      /* [channels][n_mels][k0] */
    q3v_se_block blk[Q3V_SE_BLOCKS];
    q3v_conv mfa;                     /* [mfa][3 channels][1] */
    q3v_conv asp_tdnn, asp_conv;      /* [att][3 mfa][1], [mfa][att][1] */
    q3v_conv fc;                      /* [dim][2 mfa][1] */
} pn_q3tts_spk;

/** Mel frames for n samples: 1 + (n + 2 * 384 - 1024) / 256 (0 when too short). */
size_t pn_q3tts_spk_mel_frames(size_t n);

/** 128 x frames log-mel (channel-first) of 24 kHz audio into mel (128 * frames). 0, or -1. */
int pn_q3tts_spk_mel(const float *wav, size_t n, float *mel);

/** x-vector (spk->dim floats) of a 128 x frames log-mel. 0, or -1 (allocation failure, frames < 1).
 *  Thread-safe: yes (scratch per call). Reentrant: yes. Signal-safe: no */
int pn_q3tts_spk_embed(const pn_voc_ops *ops, const pn_q3tts_spk *spk, const float *mel, int frames, float *out);

#endif /* PN_MODELS_QWEN3TTS_VOICE_H */
