/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert.h
 * @brief  NemotronLabs VoiceChat (NeMo HF layout: one F32 model.safetensors + config.json + rnnt_tokenizer/) and
 *         its LLM tokenizer folder (Nemotron-Nano-9B-v2: config.json + tokenizer.json) -> one GGUF, arch
 *         `voicechat`, the `ref` artifact.
 *
 * Storage: the Nemotron-H LLM (layers, token embedding, text and function heads) and the FastConformer encoder +
 * projection as BF16 by round-to-nearest-even (torch's cast); the mel front end, RNN-T, TTS, codec, RVQ and voice
 * latents as F32, byte-equal; the I64 buffers as int32 metadata arrays `voicechat.buf.<name>`. No tensor is split,
 * fused or transformed: every GGUF tensor equals its source or its exact BF16 cast (dims in GGUF order). Names:
 * the LLM under llama.cpp `nemotron_h` names (token_embd, output, func_head, output_norm, blk.N.*; A_log kept as
 * `ssm_a_log`), the rest under short prefixes (enc., enc_proj., mel., rnnt.pred., rnnt.joint., tts., tts.cas.,
 * tts.subword., codec., vc.). Metadata: the hyper-parameters (from both config.json files, plus the reference
 * code's constants that no config holds), the special token ids, three tokenizers (the LLM byte-BPE, the RNN-T
 * SentencePiece model as bytes, the TTS character vocabulary) and the sha256 of every source file. Deterministic.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_VOICECHAT_CONVERT_H
#define PN_VOICECHAT_CONVERT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *model_dir;  /* config.json, model.safetensors, rnnt_tokenizer/ */
    const char *llm_dir;    /* the LLM tokenizer folder: config.json, tokenizer.json */
    const char *out;        /* the GGUF to write */
    const char *source;     /* provenance, written as voicechat.source.repo (may be NULL) */
    const char *llm_source; /* provenance of llm_dir, voicechat.source.llm_repo (may be NULL) */
    int metadata_only;      /* 1: metadata, no tensors (header checks) */
} pn_vc_conv_opts;

/**
 * Convert. Prints the sha256 of the sources and of the output on stdout.
 *
 * @return  0, or -1 with a stderr line naming what failed
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_voicechat_convert(const pn_vc_conv_opts *opts);

/** `moltra-convert voicechat <model_dir> <llm_dir> <out.gguf> [...]`: argv[0] is "voicechat". Exit 0, 1 or 2. */
int pn_voicechat_convert_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_VOICECHAT_CONVERT_H */
