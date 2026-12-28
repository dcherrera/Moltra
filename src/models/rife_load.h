/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_load.h
 * @brief  Bind an open RIFE GGUF (arch `rife`, from moltra-convert rife, plain or a decoded .ingot)
 *         to the forward's 158 tensor pointers, after checking every name, shape and type.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_RIFE_LOAD_H
#define PN_MODELS_RIFE_LOAD_H

#include <stddef.h>

#include "rife_arch.h"
#include "src/formats/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float *t[PN_RIFE_TENSORS];  /* host pointers into the file, pn_rife_expected() order */
    int pad_to;                       /* rife.pad_to */
} pn_rife_weights;

/**
 * Check `f` (arch `rife`, version 4.25, the scale list and block channels of rife_arch.h, exactly the
 * 158 tensors in order, f32, GGUF dims = torch shape reversed) and point `w` at its tensors. A coded
 * GGUF's tensors must be acquired first (pn_gguf_acquire).
 *
 * @return  0, or -1 with the first mismatch in err
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_rife_bind(pn_gguf_file *f, pn_rife_weights *w, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PN_MODELS_RIFE_LOAD_H */
