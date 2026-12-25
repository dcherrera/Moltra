/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_modes.h
 * @brief  The ACE-Step edit modes as the C reference builds them: the DiT context of a source song (cover: its FSQ
 *         round trip, mask 1; repaint: the region silenced with mask 1, the rest the source with mask 0), the latent
 *         and waveform splices that keep the source outside a repainted region, and the silence padding of a source
 *         whose region runs past its ends (extend).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_MODES_H
#define PN_ACESTEP_MODES_H

#include <stddef.h>

#include "acestep_cond.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PN_ACE_TEXT2MUSIC = 0,  /* no source: codes (planned) or silence */
    PN_ACE_COVER = 1,       /* restyle a source: its FSQ round trip as the context */
    PN_ACE_REPAINT = 2      /* regenerate a region of a source (past its ends: extend) */
} pn_ace_mode;

/**
 * The context [T][2 * latent_ch] for a source task on src[n_src][latent_ch] (T frames, the silence latent past the
 * source): cover = the tokenizer -> detokenizer round trip of the source (frames it covers), mask 1; repaint = frames
 * [t0, t1) silence with mask 1, the others the source with mask 0. 0 or -1.
 */
int pn_ace_mode_context(const pn_ace_cond *c, pn_ace_mode mode, const float *src, int n_src, int T, int t0, int t1,
                        float *ctx);

/** Repaint: x0[t] = src[t] outside [t0, t1) for t < min(n_src, T) (latents [.][L]). */
void pn_ace_latent_splice(float *x0, const float *src, int n_src, int T, int L, int t0, int t1);

/** Repaint: planar audio[ch][frames] takes src[ch][src_frames] outside samples [s0, s1) (first min frames). */
void pn_ace_wave_splice(float *audio, int ch, size_t frames, const float *src, size_t src_frames, size_t s0, size_t s1);

/**
 * Extend: planar src[ch][n] padded with silence on the left when start_s < 0 (by -start_s) and on the right when
 * end_s runs past the source (end_s < 0 = the source end) into *out (malloc'd, *n_out frames at `rate`); *t0 / *t1 =
 * the region in latent frames of the padded source (hop samples each; an open end = the source end, or the left pad
 * when start_s < 0). 0, or -1 (an empty region).
 */
int pn_ace_outpaint(const float *src, int ch, size_t n, int rate, int hop, double start_s, double end_s, float **out,
                    size_t *n_out, int *t0, int *t1);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_MODES_H */
