/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_convert.h
 * @brief  Z-Image Hugging Face checkpoint (diffusers layout) -> one BF16 GGUF holding the DiT,
 *         the text encoder (layers it runs) and the VAE, with the tokenizer and chat template.
 *
 * @status None
 * @issues None
 * @todo   None
 */

/*
 * Tensor names: `dit.` + the diffusers name (`all_x_embedder.2-1.` -> `x_embedder.`,
 * `all_final_layer.2-1.` -> `final_layer.`); the text encoder under its llama.cpp Qwen3 names
 * (`token_embd.weight`, `blk.N.attn_q.weight`, `output_norm.weight`, ...) so the dense decoder
 * loads it with the `zimage.te` key prefix; `vae.` + the diffusers name. The text encoder's last
 * layer is dropped: the model reads hidden_states[-2].
 * Every value is stored BF16; an F32 source tensor must hold bf16 values exactly (its low 16
 * bits zero), else the conversion fails naming the tensor. Deterministic.
 */
#ifndef PN_ZIMAGE_CONVERT_H
#define PN_ZIMAGE_CONVERT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *hf_dir;          /* transformer/, text_encoder/, vae/, tokenizer/, scheduler/ */
    const char *out_path;        /* the GGUF */
    const char *source_repo;     /* recorded as zimage.source.repo, or NULL */
    const char *source_revision; /* recorded as zimage.source.revision, or NULL */
    int metadata_only;           /* write the metadata with no tensors (header check) */
    int skip_source_sha256;      /* do not hash the source files (tests) */
} pn_zimconv_opts;

/**
 * Convert. Prints the output's sha256 on stdout.
 *
 * @return  0, or -1 with a stderr line naming what failed
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_zimage_convert(const pn_zimconv_opts *opts);

#ifdef __cplusplus
}
#endif

#endif /* PN_ZIMAGE_CONVERT_H */
