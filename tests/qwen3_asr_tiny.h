/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_tiny.h
 * @brief  Tiny synthetic `qwen3asr` GGUF writer (fixed seed) for the Qwen3-ASR load tests.
 * @status Done.
 * @issues None
 * @todo   None
 *
 * Audio tower: 128 mels, 8 conv channels, d_model 128 (2 heads x 64, the encoder attention's
 * head dim), FFN 256, 2 layers, output 128. Decoder: dense Qwen3, 2 layers, 128 wide, 2 heads x
 * 64 (1 KV head), FFN 256, qk-norm, an untied head (or tied), vocab 512 (the qwen4exp tiny vocab; its
 * specials stand in for the audio tokens). Matrices BF16, vectors F32.
 */
#ifndef PN_TEST_QWEN3_ASR_TINY_H
#define PN_TEST_QWEN3_ASR_TINY_H

/** Write the tiny model to `path` (its folder must exist). 0 or -1. */
int qwen3_asr_tiny_write(const char *path);

/** The same model with its head tied to token_embd (no output.weight), as Qwen3-ASR 1.7B. 0 or -1. */
int qwen3_asr_tiny_write_tied(const char *path);

#endif /* PN_TEST_QWEN3_ASR_TINY_H */
