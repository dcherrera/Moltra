/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_load.h
 * @brief  The Qwen3-ASR audio tower from a `qwen3asr` GGUF (plain, or a kept .ingot already acquired): hyper-
 *         parameters, token ids, encoder weights (matrices point into the mapping in their stored type, vectors are
 *         f32 copies), with every shape checked. The decoder half loads through the dense Qwen3 loader. Also the
 *         transcript token text (pn_asr_token_bytes).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_LOAD_H
#define PN_QWEN3_ASR_LOAD_H

#include <stdbool.h>
#include <stddef.h>

#include "../formats/gguf.h"
#include "qwen3_asr.h"

typedef struct pn_qwen3_asr_model {
    pn_asr_hparams hp;
    pn_asr_encoder_weights enc;
    float **owned;   /* f32 copies of the vectors */
    int n_owned, cap_owned;
    const pn_asr_ops *ops;                              /* the encoder's backend; NULL = the CPU reference */
    void (*ops_free)(struct pn_qwen3_asr_model *m);     /* releases what `ops` holds; NULL on the CPU */
} pn_qwen3_asr_model;

#if defined(USE_CUDA) && defined(PN_HAVE_ASR_CUDA)
/* The K80 encoder (qwen3_asr_ops_cuda.c): sets m->ops when the decoder loaded on the die, else does nothing. 0, -1. */
int pn_qwen3_asr_cuda_attach(void *model, pn_qwen3_asr_model *m, char *err, size_t err_cap);
/* A coded GGUF headed for the die: the tensors loading reads on the host (vectors, the embedding,
 * the stem, the tower head); the GPU uploads decode the rest layer by layer. ctx: the gguf. */
bool pn_qwen3_asr_host_pick(const char *name, void *gguf);
#endif

/** Read the audio tower of `gguf` (which must outlive the result). NULL with a reason in err. */
pn_qwen3_asr_model *pn_qwen3_asr_attach(pn_gguf_file *gguf, char *err, size_t err_cap);

/** Free what attach made (NULL-safe; takes the engine's void *). */
void pn_qwen3_asr_free(void *model);

struct ft_tokenizer;

/** A generated token's bytes (qwen3_asr.c): on a byte-level BPE vocab its symbols (Ġ for a space, Ã¤ for ä) are
 * mapped back to the bytes they stand for. New string (caller frees), or NULL. */
char *pn_asr_token_bytes(struct ft_tokenizer *tok, int id);

/** The decoder's KV ring for one transcription piece (qwen3_asr.c): the operator's ctx_cap (0 = none) lowered to
 * what the longest piece needs (its audio rows, the prompt, the default new tokens), never raised. */
int pn_asr_ring_cap(int ctx_cap, const pn_asr_hparams *hp);

/** The longest piece (seconds) a ring of `ring` rows holds, the inverse of pn_asr_ring_cap: the reference's 1200 s
 * for the default ring, less for a smaller ctx_cap (pieces are then cut there). <= 0: the ring holds no audio. */
double pn_asr_pass_seconds(int ring, const pn_asr_hparams *hp);

#endif /* PN_QWEN3_ASR_LOAD_H */
