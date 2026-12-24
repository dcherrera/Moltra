/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3asr_convert.h
 * @brief  Qwen3-ASR Hugging Face checkpoint (BF16 safetensors) -> one BF16 GGUF, arch `qwen3asr`.
 *
 * Every tensor is copied as stored (BF16 bytes, no conversion), dims in GGUF order: the audio tower under its
 * Hugging Face name minus `thinker.`, the text decoder under llama.cpp names (token_embd, blk.N.*, output_norm,
 * output) with llama-style `qwen3asr.*` keys, so the dense Qwen3 loader reads it unchanged. The tied output head is
 * left out when it is byte-equal to the token embedding (`qwen3asr.tied_head` = true). Metadata: the audio and text
 * hyper-parameters, the special token ids, the Qwen2 byte-BPE tokenizer (vocab.json + merges.txt +
 * tokenizer_config.json), the chat template and the source shards' sha256. Deterministic.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3ASR_CONVERT_H
#define PN_QWEN3ASR_CONVERT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *model_dir;  /* config.json, model.safetensors.index.json, shards, tokenizer files */
    const char *out;        /* the GGUF to write */
    const char *source;     /* provenance string written as qwen3asr.source.repo (may be NULL) */
    int keep_head;          /* 1: write the head even when it equals the embedding */
    int metadata_only;      /* 1: metadata, no tensors (header checks) */
} pn_q3asr_conv_opts;

/**
 * Convert. Prints the sha256 of the source shards and of the output on stdout.
 *
 * @return  0, or -1 with a stderr line naming what failed
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_qwen3asr_convert(const pn_q3asr_conv_opts *opts);

/** `moltra-convert qwen3-asr <hf_dir> <out.gguf> [...]`: argv[0] is "qwen3-asr". Exit status 0, 1 or 2. */
int pn_qwen3asr_convert_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN3ASR_CONVERT_H */
