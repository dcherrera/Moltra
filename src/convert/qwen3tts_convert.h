/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_convert.h
 * @brief  Qwen3-TTS-12Hz Hugging Face checkpoint -> one GGUF, arch `qwen3tts`.
 *
 * Sources: `model.safetensors` (talker, code predictor, speaker encoder; BF16) and `speech_tokenizer/
 * model.safetensors` (the 12.5 Hz codec; F32), copied as stored, dims in GGUF order. The talker is a Qwen3 LM over
 * the codec vocab: layers, norm, codec embedding (token_embd) and codec head (output) get llama.cpp names; the rest HF;
 * codec tensors get a `codec.` prefix. Keys: `qwen3tts.*` (talker, llama-style), `qwen3tts.cp.*` (code predictor),
 * codec hyper-parameters and ids, token ids, sampling defaults, the three configs verbatim, the byte-BPE tokenizer,
 * sha256 of both.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3TTS_CONVERT_H
#define PN_QWEN3TTS_CONVERT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *model_dir;  /* config.json, generation_config.json, model.safetensors, speech_tokenizer/, BPE files */
    const char *out;        /* the GGUF to write */
    const char *source;     /* provenance string written as qwen3tts.source.repo (may be NULL) */
    int metadata_only;      /* 1: metadata, no tensors (header checks) */
} pn_q3tts_conv_opts;

/**
 * Convert. Prints the sha256 of both sources and of the output on stdout.
 *
 * @return  0, or -1 with a stderr line naming what failed
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_qwen3tts_convert(const pn_q3tts_conv_opts *opts);

/** `moltra-convert qwen3tts <hf_dir> <out.gguf> [--source REPO@REV] [--metadata-only]`: 0, 1 failed, 2 usage. */
int pn_qwen3tts_convert_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN3TTS_CONVERT_H */
