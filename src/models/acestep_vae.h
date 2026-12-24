/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_vae.h
 * @brief  The ACE-Step 1.5 Oobleck VAE decoder (`decoder.*` of the `oobleck-vae` GGUF, weight norm already folded)
 *         on the vocoder op table: conv1 (k 7) -> per block Snake, ConvTranspose1d (k = 2s, pad s/2, so T * s out)
 *         and 3 residual units (Snake, conv k 7 dilation 1 / 3 / 9, Snake, conv k 1, + skip) -> Snake -> conv2
 *         (k 7, no bias). Snake is x + sin^2(e^alpha x) / (e^beta + 1e-9). Channels and strides come from the
 *         config (decoder_channels x channel_multiples, downsampling_ratios reversed): 2048 -> ... -> 128 -> 2 at
 *         1920 samples per latent frame for ACE-Step.
 *
 * Latents are [T][latent_ch] time-major (the DiT layout); audio is planar [audio_ch][T * hop].
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_VAE_H
#define PN_ACESTEP_VAE_H

#include "../formats/gguf.h"
#include "vocoder_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_VAE_MAX_BLOCKS 8

typedef struct {
    pn_vbuf a1, b1, w1, c1, a2, b2, w2, c2;  /* snake1 alpha / beta, conv k7 (+bias), snake2, conv k1 (+bias) */
    int dilation;
} pn_ace_vae_res;

typedef struct {
    pn_vbuf alpha, beta, w, bias;  /* snake on c_in, ConvTranspose1d c_in -> c_out */
    int c_in, c_out, stride;
    pn_ace_vae_res res[3];
} pn_ace_vae_block;

/** Encoder block: 3 residual units at c_in, snake, strided Conv1d c_in -> c_out (k = 2s, pad ceil(s / 2)). */
typedef struct {
    pn_vbuf alpha, beta, w, bias;
    int c_in, c_out, stride;
    pn_ace_vae_res res[3];
} pn_ace_vae_eblock;

/** The encoder (`encoder.*`, when the file has it): conv1 (k 7) -> blocks -> snake -> conv2 (k 3) to 2 x latent_ch
 *  (mean, then scale; the encode keeps the mean). */
typedef struct {
    int loaded;
    pn_vbuf w1, b1;
    pn_ace_vae_eblock blk[PN_ACE_VAE_MAX_BLOCKS];
    pn_vbuf alpha, beta, w2, b2;
} pn_ace_vae_enc;

typedef struct pn_ace_vae {
    const pn_voc_ops *ops;
    int latent_ch, audio_ch, n_blocks, hop, max_ch;
    pn_vbuf w1, b1;              /* conv1 latent_ch -> channels[0], k 7 */
    pn_ace_vae_block blk[PN_ACE_VAE_MAX_BLOCKS];
    pn_vbuf alpha, beta, w2;     /* final snake, conv2 -> audio_ch (no bias) */
    pn_ace_vae_enc enc;          /* audio -> latents (edit modes) */
} pn_ace_vae;

/** Load the decoder from an opened `oobleck-vae` GGUF; everything is copied into backend buffers (the GGUF may be
 *  closed after). 0, or -1 with a stderr line. */
int pn_ace_vae_load(pn_ace_vae *v, pn_gguf_file *f, const pn_voc_ops *ops);
void pn_ace_vae_free(pn_ace_vae *v);

/**
 * Encode planar audio[audio_ch][n] (48 kHz) into latent[n / hop][latent_ch] (time-major, the mean) in one window.
 * Needs the encoder (enc.loaded). Returns the latent frames, or -1.
 */
int pn_ace_vae_encode(const pn_ace_vae *v, const float *audio, int n, float *latent);

/**
 * The C reference's tiled encode: windows of chunk latent frames (x hop samples) with overlap frames of context on
 * each side (overlap halved until the stride is positive), each window's core kept (trims rounded from the window's
 * own frames per sample). `cancel` (may be NULL) is asked before each window: -2. Returns the frames, or -1.
 */
int pn_ace_vae_encode_tiled(const pn_ace_vae *v, const float *audio, int n, int chunk, int overlap, float *latent,
                            int (*cancel)(void *), void *user);

/** Receptive field of one output sample, in latent frames on each side (for choosing a tile overlap). */
int pn_ace_vae_reach(const pn_ace_vae *v);

/** Decode latent[T][latent_ch] -> audio[audio_ch][T * hop] in one window. 0 or -1. */
int pn_ace_vae_decode(const pn_ace_vae *v, const float *latent, int T, float *audio);

/**
 * Overlap-discard tiles (the C reference's rule): stride = chunk - 2 * overlap (overlap halved until positive); tile
 * i decodes latent [i * stride - overlap, (i + 1) * stride + overlap) clipped to [0, T) and keeps its core. T <= chunk
 * decodes in one window. `cancel` (may be NULL) is asked before each tile; nonzero stops with -2. 0, -1 or -2.
 */
int pn_ace_vae_decode_tiled(const pn_ace_vae *v, const float *latent, int T, int chunk, int overlap, float *audio,
                            int (*cancel)(void *), void *user);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_VAE_H */
