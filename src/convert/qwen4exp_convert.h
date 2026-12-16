/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert.h
 * @brief  Qwen4 Hugging Face checkpoint (BF16 safetensors) -> GGUF converter.
 *
 * Outputs the published layout (names, merged/split forms, metadata) so llama.cpp and
 * Pantheon read it: a trunk file (engram inside, or as shard 2 of a two-shard split) and a
 * separate MTP file. Q8_0 mode quantizes every matmul weight with whole 32-blocks; BF16
 * mode mirrors llama.cpp's --outtype bf16 (for byte comparison). Deterministic.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_CONVERT_H
#define PN_QWEN4EXP_CONVERT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PN_Q4CONV_Q8_0 = 0,
    PN_Q4CONV_BF16 = 1,
} pn_q4conv_mode;

typedef struct {
    const char *model_dir;    /* config.json, index, shards, tokenizer-compat/ */
    const char *out_trunk;    /* trunk GGUF (shard 1 when out_engram is set) */
    const char *out_engram;   /* engram shard (split.* keys), or NULL: engram in the trunk */
    const char *out_mtp;      /* MTP GGUF, or NULL: not written */
    pn_q4conv_mode mode;
    int metadata_only;        /* write the trunk's metadata with no tensors (header check) */
} pn_q4conv_opts;

/**
 * Convert. Prints each output's sha256 on stdout.
 *
 * @return  0, or -1 with a stderr line naming what failed
 *
 * Thread-safe: no (pn_qmv-free, but large static-free buffers per call). Reentrant: yes.
 * Signal-safe: no
 */
int pn_qwen4exp_convert(const pn_q4conv_opts *opts);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_CONVERT_H */
