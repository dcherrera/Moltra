/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_codec.h
 * @brief  The Qwen3-TTS-12Hz codec decoder (16 codebooks at 12.5 Hz -> 24 kHz) on the vocoder op table.
 * @status complete
 * @issues None
 * @todo   - [ ] the codec encoder (reference audio -> codes) for ICL voices
 *
 * Forward (reference `modeling_qwen3_tts_tokenizer_v2.py`): codebook rows summed per group (first = codebook 0,
 * rest = 1-15) -> output_proj -> causal conv k3 -> 8-layer causal sliding-window transformer -> 2 x
 * (transposed conv k2 s2 + ConvNeXt) -> conv k7 -> 4 x (SnakeBeta, transposed conv 2r/r, residual units at
 * dilations 1/3/9) -> SnakeBeta -> conv k7 -> clamp to +-1. Causal conv: left pad (k-1)·d; transposed conv: the
 * last k - stride samples dropped. Layer scales and ConvNeXt gamma are folded into the weights before them at
 * load, so the table needs no extra scale op. Decode runs in chunks of 300 frames with 25 frames of left context.
 */
#ifndef PN_MODELS_QWEN3TTS_CODEC_H
#define PN_MODELS_QWEN3TTS_CODEC_H

#include "vocoder_ops.h"

#define Q3C_CODEBOOKS 16
#define Q3C_BLOCKS 4
#define Q3C_UPS 2
#define Q3C_CHUNK 300
#define Q3C_LEFT_CONTEXT 25

typedef struct { pn_vbuf w, b; } q3c_lin;          /* b.ptr NULL: no bias */
typedef struct { pn_vbuf alpha, beta; } q3c_snake; /* logs, as stored */

typedef struct {
    pn_vbuf in_norm, q, k, v, o, post_norm, gate, up, down;   /* o / down carry the layer scales */
} q3c_layer;

typedef struct {
    q3c_lin up;          /* transposed conv [C][C][2], stride 2 */
    q3c_lin dw;          /* depthwise causal conv [C][1][7] */
    pn_vbuf ln_w, ln_b;  /* LayerNorm, eps 1e-6 */
    q3c_lin pw1, pw2;    /* [4C][C], [C][4C] (pw2 carries gamma) */
} q3c_upstage;

typedef struct {
    q3c_snake a1, a2;
    q3c_lin c1, c2;      /* conv k7 dilated, conv k1 */
} q3c_resunit;

typedef struct {
    q3c_snake act;
    q3c_lin up;          /* transposed conv [c_in][c_out][2 rate], stride rate */
    q3c_resunit res[3];  /* dilations 1, 3, 9 */
} q3c_block;

typedef struct {
    int codebook_size, vq_dim, vq_out;   /* 2048 codes of 256; groups projected to 512 */
    int latent, hidden, heads, head_dim, layers, ffn, window, decoder_dim;
    int rates[Q3C_BLOCKS], up_ratios[Q3C_UPS];
    float rope_theta, rms_eps;
    pn_vbuf codebook[Q3C_CODEBOOKS];   /* [size][dim] = embedding_sum / max(cluster_usage, 1e-5) */
    pn_vbuf group_proj[2];             /* output_proj of the first / rest group [vq_out][vq_dim] (1x1) */
    q3c_lin pre_conv;                  /* [latent][vq_out][3] */
    q3c_lin t_in, t_out;               /* [hidden][latent], [latent][hidden] */
    q3c_layer *layer;
    pn_vbuf t_norm;
    q3c_upstage stage[Q3C_UPS];
    q3c_lin dec_in;                    /* [decoder_dim][latent][7] */
    q3c_block blk[Q3C_BLOCKS];
    q3c_snake final_act;
    q3c_lin dec_out;                   /* [1][decoder_dim / 16][7] */
} pn_q3tts_codec;

/** Samples per frame (prod of up_ratios and rates: 1920 for the shipped codec). */
int pn_q3tts_codec_upsample(const pn_q3tts_codec *c);

/**
 * Decode `t` frames of codes ([t][16], each 0..codebook_size-1) into `pcm` (t * upsample samples), one pass, no
 * chunking. 0, or -1 (bad code or allocation failure).
 * Thread-safe: yes (scratch per call). Reentrant: yes. Signal-safe: no
 */
int pn_q3tts_codec_decode(const pn_voc_ops *ops, const pn_q3tts_codec *c, const int *codes, int t, float *pcm);

/** As the reference's chunked_decode: chunks of `chunk` frames, each with up to `left` frames of left context
 *  whose samples are dropped. 0 or -1. */
int pn_q3tts_codec_decode_chunked(const pn_voc_ops *ops, const pn_q3tts_codec *c, const int *codes, int t,
                                  int chunk, int left, float *pcm);

#endif /* PN_MODELS_QWEN3TTS_CODEC_H */
