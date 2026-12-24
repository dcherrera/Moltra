/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3_asr_load.h
 * @brief  The Qwen3-ASR audio tower from a `qwen3asr` GGUF (plain, or a kept .ingot already acquired): hyper-
 *         parameters, token ids, encoder weights (matrices point into the mapping in their stored type, vectors are
 *         f32 copies), with every shape checked. The decoder half loads through the dense Qwen3 loader.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN3_ASR_LOAD_H
#define PN_QWEN3_ASR_LOAD_H

#include <stddef.h>

#include "../formats/gguf.h"
#include "qwen3_asr.h"

typedef struct pn_qwen3_asr_model {
    pn_asr_hparams hp;
    pn_asr_encoder_weights enc;
    float **owned;   /* f32 copies of the vectors */
    int n_owned, cap_owned;
} pn_qwen3_asr_model;

/** Read the audio tower of `gguf` (which must outlive the result). NULL with a reason in err. */
pn_qwen3_asr_model *pn_qwen3_asr_attach(pn_gguf_file *gguf, char *err, size_t err_cap);

/** Free what attach made (NULL-safe; takes the engine's void *). */
void pn_qwen3_asr_free(void *model);

#endif /* PN_QWEN3_ASR_LOAD_H */
