/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_fsq.h
 * @brief  ACE-Step 1.5 FSQ codes: a 5 Hz LM code (0..63,999) -> its 6 quantized values, the inverse (nearest level
 *         per dimension) for the tokenizer side, and the LM token id <-> code mapping. Levels [8, 8, 8, 5, 5, 5],
 *         digits least significant first, value d / ((L - 1) / 2) - 1 (symmetric levels, one quantizer).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_FSQ_H
#define PN_ACESTEP_FSQ_H

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_FSQ_DIMS 6
#define PN_ACE_FSQ_CODES 64000
#define PN_ACE_AUDIO_CODE_TOKEN0 151669   /* <|audio_code_0|> in the 5 Hz LM vocab */

/** The 6 values of `code` into `out`. Returns 0, or -1 when code is outside 0..63,999. */
int pn_ace_fsq_decode(int code, float out[PN_ACE_FSQ_DIMS]);

/** The code whose values are nearest to `v` per dimension (values clamped to [-1, 1]). */
int pn_ace_fsq_encode(const float v[PN_ACE_FSQ_DIMS]);

/** The tokenizer's quantizer on project_in's raw outputs: per dimension floor((L - 1)(tanh(x) + 1) / 2 + 0.5), clamped
 *  (the C reference's fsq_encode_index), as a code. */
int pn_ace_fsq_quantize(const float raw[PN_ACE_FSQ_DIMS]);

/** LM token id -> code, or -1 when the id is not a valid audio code token. */
int pn_ace_code_of_token(int token_id);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_FSQ_H */
