/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   hf_bpe_tokenizer.h
 * @brief  A Hugging Face Qwen2-style byte-BPE tokenizer folder -> the GGUF tokenizer.ggml.* keys, for converters.
 *
 * Reads vocab.json, the added tokens (tokenizer_config.json added_tokens_decoder and / or added_tokens.json),
 * merges.txt (the "#version" header skipped) and the chat template (chat_template.jinja, else
 * chat_template.json). Token types follow llama.cpp's converter: an added token that is marked special or
 * looks special (<|...|>, <pad>, <mask>, ...) is CONTROL, any other added token USER_DEFINED, a vocab token
 * NORMAL, an id with no token "[PADn]" UNUSED. eos / pad ids come from tokenizer_config.json.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_HF_BPE_TOKENIZER_H
#define PN_HF_BPE_TOKENIZER_H

#include <stddef.h>

#include "tt/convert/ft_gguf_write.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pn_hf_bpe pn_hf_bpe;

/**
 * Load a tokenizer folder. `vocab_size` 0 = the largest id + 1; otherwise every id must be below it and the
 * missing ids are padded. Returns NULL with a message in `err` on failure.
 */
pn_hf_bpe *pn_hf_bpe_load(const char *model_dir, int vocab_size, char *err, size_t err_cap);

/** Number of token ids (vocab_size). */
int pn_hf_bpe_n_tokens(const pn_hf_bpe *t);

/** The id of a token string, or -1. */
int pn_hf_bpe_token_id(const pn_hf_bpe *t, const char *text);

/**
 * Write tokenizer.ggml.model = "gpt2", .pre = "qwen2", .tokens, .token_type, .merges, .eos_token_id,
 * .padding_token_id, .add_bos_token / .add_eos_token = false, and tokenizer.chat_template when present.
 * 0, or -1 with a message (eos_token / pad_token missing from the vocab).
 */
int pn_hf_bpe_write_kv(const pn_hf_bpe *t, ft_gguf_kv_buffer *kv, char *err, size_t err_cap);

void pn_hf_bpe_free(pn_hf_bpe *t);

/** Load + write + free in one call. 0 or -1 (err). */
int pn_hf_bpe_tokenizer_kv(const char *model_dir, int vocab_size, ft_gguf_kv_buffer *kv, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PN_HF_BPE_TOKENIZER_H */
