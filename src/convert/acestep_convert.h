/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert.h
 * @brief  ACE-Step 1.5 Hugging Face checkpoint (BF16 safetensors + silence_latent.pt) -> four GGUFs:
 *
 *           acestep-v15-turbo.gguf      arch `acestep-dit`: every DiT / condition encoder / (de)tokenizer tensor
 *                                       BF16 as stored under its HF name, plus `silence_latent` F32 [15000, 64]
 *                                       (the .pt's [1, 64, 15000] transposed), `acestep.*` hyper-parameters
 *           acestep-5Hz-lm-1.7B.gguf    arch `qwen3` (llama.cpp names), the 5 Hz LM planner, BF16, tied head,
 *                                       its byte-BPE tokenizer (217,204 ids incl. the audio-code tokens)
 *           qwen3-embedding-0.6B.gguf   arch `qwen3`, the caption text encoder, BF16, tied head, tokenizer
 *           oobleck-vae.gguf            arch `oobleck-vae`: weight norm folded to F32 `<conv>.weight`
 *                                       (g * v / ||v||, norm over all but dim 0, in double), biases and Snake
 *                                       alpha / beta BF16 as stored; encoder + decoder
 *
 *         Every file carries the sha256 of the source files it was made from. Deterministic.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_CONVERT_H
#define PN_ACESTEP_CONVERT_H

#ifdef __cplusplus
extern "C" {
#endif

/** Which files to write (bits); 0 = all four. */
enum {
    PN_ACESTEP_DIT = 1u,
    PN_ACESTEP_LM = 2u,
    PN_ACESTEP_TE = 4u,
    PN_ACESTEP_VAE = 8u,
};

typedef struct {
    const char *hf_dir;   /* acestep-v15-turbo/, acestep-5Hz-lm-1.7B/, Qwen3-Embedding-0.6B/, vae/ */
    const char *out_dir;  /* the GGUFs are written here (must exist) */
    const char *source;   /* provenance "repo@revision" (may be NULL) */
    unsigned parts;       /* PN_ACESTEP_* bits, 0 = all */
} pn_acestep_conv_opts;

/**
 * Convert. Prints the sha256 of every source file read and of every GGUF written on stdout.
 *
 * @return  0, or -1 with a stderr line naming what failed
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_acestep_convert(const pn_acestep_conv_opts *opts);

/** `moltra-convert acestep <hf_dir> <out_dir> [--only dit,lm,te,vae] [--source REPO@REV]`; argv[0] = "acestep". */
int pn_acestep_convert_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_CONVERT_H */
