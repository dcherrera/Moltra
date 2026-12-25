/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3tts_model.h
 * @brief  Qwen3-TTS-12Hz model attachment: everything beside the talker's dense Qwen3 stack (which pn_load runs on
 *         the dense path): text embedding + projection, code predictor, speaker encoder, codec, ids, sampling.
 * @status complete
 * @issues None
 * @todo   - [ ] profiles below f32 for the code predictor / text projection (bf16 kept on the Mac, f16 on the K80)
 *
 * Read from a `moltra-convert qwen3tts` GGUF, which must outlive the attachment. The text embedding and the
 * code-predictor input tables stay BF16 in the mapping (one row is looked up at a time); every weight the op table
 * reads is an f32 copy made at attach: the codebooks as embedding_sum / max(cluster_usage, 1e-5), the codec's layer
 * scales folded into o_proj / down_proj and ConvNeXt gamma into pwconv2.
 */
#ifndef PN_MODELS_QWEN3TTS_MODEL_H
#define PN_MODELS_QWEN3TTS_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "../formats/gguf.h"
#include "qwen3tts_codec.h"
#include "qwen3tts_sample.h"
#include "qwen3tts_voice.h"
#include "vocoder_ops.h"

#define Q3T_CODEBOOKS 16
#define Q3T_MAX_CP_LAYERS 8
#define Q3T_MAX_LANGS 32

struct q3t_cp_backend;

typedef struct {
    pn_vbuf in_norm, q, k, v, o, q_norm, k_norm, post_norm, gate, up, down;
} q3t_cp_layer;

typedef struct {
    int layers, d, heads, kv_heads, head_dim, ffn, vocab;   /* 5, 1024, 16, 8, 128, 3072, 2048 */
    float eps, theta;
    q3t_cp_layer layer[Q3T_MAX_CP_LAYERS];
    pn_vbuf norm, proj_w, proj_b;                          /* small_to_mtp_projection [d][talker d] */
    pn_vbuf head[Q3T_CODEBOOKS - 1];                       /* [vocab][d] */
    const uint16_t *emb[Q3T_CODEBOOKS - 1];                /* BF16 [vocab][talker d], in the mapping */
} q3t_code_predictor;

typedef struct pn_q3tts_model {
    const pn_voc_ops *ops;
    int d, text_vocab, codec_vocab;                        /* 2048, 151936, 3072 */
    int codec_pad, codec_bos, codec_eos, think, nothink, think_bos, think_eos;
    int tts_bos, tts_eos, tts_pad, im_start, im_end, assistant;
    int n_langs;
    char lang_name[Q3T_MAX_LANGS][16];
    int lang_id[Q3T_MAX_LANGS];
    pn_q3t_sampling talker_sampling, cp_sampling;
    int max_frames;
    const uint16_t *text_emb;                              /* BF16 [text_vocab][d] */
    const uint16_t *codec_emb;                             /* BF16 [codec_vocab][d] (token_embd) */
    pn_vbuf fc1_w, fc1_b, fc2_w, fc2_b;                    /* text projection, f32 */
    q3t_code_predictor cp;
    pn_q3tts_spk spk;
    pn_q3tts_codec codec;
    q3c_layer codec_layers[16];
    const struct q3t_cp_backend *cp_dev;                   /* code predictor on a device (qwen3tts_cp_dev.h), or NULL */
    pn_vbuf *owned;                                        /* every buffer attach allocated */
    int n_owned, cap_owned;
} pn_q3tts_model;

/** Read everything beside the talker stack from `gguf`. NULL with a reason in err. */
pn_q3tts_model *pn_q3tts_attach(pn_gguf_file *gguf, const pn_voc_ops *ops, char *err, size_t err_cap);

/** Prompt rows one generate call may hold: role rows, the codec prefix and (non-streaming) the whole text. */
#define Q3T_PROMPT_ROWS 1024

/** The talker's KV ring for one utterance: the operator's ctx_cap (0 = none) lowered to prompt rows + max_frames. */
int pn_q3tts_ring_cap(int ctx_cap, const pn_q3tts_model *m);

/** Free what attach made (NULL-safe; takes the engine's void *). */
void pn_q3tts_free(void *model);

/** One BF16 row widened to f32 (n values). */
void pn_q3tts_bf16_row(const uint16_t *row, int n, float *out);

/** Codec language id for a name ("english", ...), or -1 (then the prompt uses the "auto" prefix). */
int pn_q3tts_lang(const pn_q3tts_model *m, const char *name);

#endif /* PN_MODELS_QWEN3TTS_MODEL_H */
