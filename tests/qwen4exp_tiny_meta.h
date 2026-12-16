/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_tiny_meta.h
 * @brief  Metadata writers for the tiny `qwen4exp` model (tests only).
 */
#ifndef PN_TEST_QWEN4EXP_TINY_META_H
#define PN_TEST_QWEN4EXP_TINY_META_H

#include "../src/formats/gguf_kv_write.h"

/** general.* + qwen4exp.* keys for a file with n_layer_all blocks (n_nextn of them MTP). */
int tiny_add_hparams(ft_gguf_kv_buffer *w, int n_layer_all, int n_nextn);

/** tokenizer.ggml.* keys: 512 tokens, 244 merges, pre "qwen4". */
int tiny_add_vocab(ft_gguf_kv_buffer *w);

#endif /* PN_TEST_QWEN4EXP_TINY_META_H */
