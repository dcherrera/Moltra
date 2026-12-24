/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   kokoro.h
 * @brief  Kokoro-82M (StyleTTS 2 / iSTFTNet) on the vocoder op table: phoneme ids + a voice's
 *         style row -> per-phoneme durations and a 24 kHz waveform. Model code calls only the
 *         op table, so the same forward runs on every backend; small host steps (embedding
 *         gather, the duration readout, the alignment expansion) go through upload / download.
 * @status None
 * @issues None
 * @todo   None
 *
 * Forward (one chunk, ids = [0] + phoneme ids + [0], <= 512 ids):
 *   ALBERT (12 x one shared layer) -> bert_encoder -> duration encoder (3 x BiLSTM + AdaLN,
 *   style s = row[128:]) -> BiLSTM -> duration_proj -> durations round(sum(sigmoid) / speed),
 *   min 1 -> expand to frames -> F0 / N curves (shared BiLSTM + 3 AdaIN res-blocks each);
 *   text encoder (3 x conv5 + LN + leaky, BiLSTM) expanded -> decoder (encode + 4 decode
 *   blocks, style row[:128]) -> iSTFTNet generator (harmonic source, 2 upsamples [10, 6], 3
 *   res-blocks each, conv_post, iSTFT n_fft 20 / hop 5): 600 samples per duration frame.
 */
#ifndef PN_MODELS_KOKORO_H
#define PN_MODELS_KOKORO_H

#include <stddef.h>
#include <stdint.h>

#include "vocoder_ops.h"

#define PN_KOKORO_MAX_IDS 512      /* ALBERT positions: 510 phonemes + the two pads */
#define PN_KOKORO_STYLE 256
#define PN_KOKORO_VOICE_ROWS 510
#define PN_KOKORO_RATE 24000
#define PN_KOKORO_SAMPLES_PER_FRAME 600

typedef struct pn_kokoro pn_kokoro;

/** Load a kokoro GGUF onto the backend. NULL with a reason in err. */
pn_kokoro *pn_kokoro_load(const char *path, const pn_voc_ops *ops, char *err, size_t err_cap);
void pn_kokoro_free(pn_kokoro *m);

/** Phoneme id of one Unicode code point, or -1 if the vocabulary has no such symbol. */
int pn_kokoro_vocab_id(const pn_kokoro *m, uint32_t codepoint);

/** Ids of a phoneme string (UTF-8), symbols outside the vocabulary dropped, at most max.
 *  Returns the count. */
int pn_kokoro_phoneme_ids(const pn_kokoro *m, const char *phonemes, int *ids, int max);

/** Preset voice ids. */
int pn_kokoro_voice_count(const pn_kokoro *m);
const char *pn_kokoro_voice_name(const pn_kokoro *m, int i);

/** Voice pack [510][256] for "af_heart" or a comma list ("af_bella,af_jessica" = mean),
 *  written to out. Returns 0, or -1 with a reason. */
int pn_kokoro_voice_pack(const pn_kokoro *m, const char *spec, float *out, char *err, size_t err_cap);

typedef struct {
    float *pcm;          /* [samples], 24 kHz */
    size_t samples;
    int *durations;      /* [n_ids + 2] frames per id (pads included) */
    int n_durations;
    float *durations_raw; /* [n_ids + 2] before rounding (a .5 tie shows here) */
} pn_kokoro_out;

/** Synthesise one chunk of n phoneme ids (no pads; 1 <= n <= 510) with style row
 *  pack[n - 1]. noise_seed drives the harmonic source's noise (a fixed seed renders the same
 *  audio). Returns 0, or -1 with a reason. */
int pn_kokoro_synth(pn_kokoro *m, const int *ids, int n, const float *style_row, float speed,
                    uint64_t noise_seed, pn_kokoro_out *out, char *err, size_t err_cap);
/** The duration path only (no decoder): out->durations, durations_raw and samples
 *  (= 600 x total frames); out->pcm stays NULL. Returns 0, or -1 with a reason. */
int pn_kokoro_durations(pn_kokoro *m, const int *ids, int n, const float *style_row, float speed,
                        pn_kokoro_out *out, char *err, size_t err_cap);
void pn_kokoro_out_free(pn_kokoro_out *out);

#endif /* PN_MODELS_KOKORO_H */
