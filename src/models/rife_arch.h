/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_arch.h
 * @brief  RIFE 4.25 (IFNet_HDv3) hyperparameters and its 158-tensor list in torch layout.
 *
 * Head (`encode.cnn0..3`) + five IFBlocks (`block0..4`). Names are the torch state_dict names
 * without the `module.` prefix; shapes are torch's (conv OIHW, ConvTranspose IOHW, beta [1,c,1,1]).
 * The converter writes them in this order; the loader checks against it.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_RIFE_ARCH_H
#define PN_RIFE_ARCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_RIFE_BLOCKS     5
#define PN_RIFE_TENSORS    158
#define PN_RIFE_PARAMS     5664776
#define PN_RIFE_PAD_TO     64
#define PN_RIFE_HEAD_CH    4      /* Head feature channels per image */
#define PN_RIFE_OUT_CH     13     /* flow 4 + mask 1 + feat 8, after PixelShuffle(2) */
#define PN_RIFE_RESCONVS   8

extern const int pn_rife_block_channels[PN_RIFE_BLOCKS];  /* 192 128 96 64 32 */
extern const int pn_rife_block_in[PN_RIFE_BLOCKS];        /* 15 28 28 28 28 */
extern const int pn_rife_scale_list[PN_RIFE_BLOCKS];      /* 16 8 4 2 1 */

typedef struct {
    char name[48];
    int ndim;
    int64_t shape[4];  /* torch order */
} pn_rife_tensor_spec;

/**
 * Fill `out` (capacity PN_RIFE_TENSORS) with every tensor in canonical order.
 *
 * @return  PN_RIFE_TENSORS
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_rife_expected(pn_rife_tensor_spec *out);

/** Elements of one spec. */
int64_t pn_rife_numel(const pn_rife_tensor_spec *t);

#ifdef __cplusplus
}
#endif

#endif /* PN_RIFE_ARCH_H */
