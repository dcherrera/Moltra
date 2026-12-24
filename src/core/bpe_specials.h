/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bpe_specials.h
 * @brief  Tokenize text that spells special tokens inline (`<|endoftext|>`, `<|im_start|>`, ...): each `<|...|>`
 *         that is in the vocab becomes its single id, the plain segments between go through the model's own
 *         encoder (byte-level BPE with its pre-split, else the tokenizer's), as reference tokenizers split on added
 *         tokens before BPE. For prompt templates of text encoders.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_BPE_SPECIALS_H
#define PN_BPE_SPECIALS_H

#include "tokenizer/tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * The ids of `text` (malloc'd, count in *n; the caller frees). NULL on failure (allocation, or a segment the
 * tokenizer cannot encode).
 *
 * Thread-safe: yes (the tokenizer is read only). Reentrant: yes. Signal-safe: no
 */
int *pn_bpe_encode_specials(ft_tokenizer *tok, const char *text, int *n);

#ifdef __cplusplus
}
#endif

#endif /* PN_BPE_SPECIALS_H */
