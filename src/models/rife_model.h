/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_model.h
 * @brief  A loaded RIFE 4.25 model (arch `rife`): the GGUF (plain or a kept .ingot), its bound weights,
 *         the op table it runs on and one sized network whose two image slots cache Head features.
 *         pn_load_ex opens it for PN_ARCH_RIFE; pn_interp_frames (moltra.h) drives it.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_MODELS_RIFE_MODEL_H
#define PN_MODELS_RIFE_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PN_RIFE_MAX_SIDE 4096  /* widest / tallest frame pn_interp_frames takes */

typedef struct pn_rife_model pn_rife_model;

/**
 * Open `path` (GGUF or a .ingot of one, arch `rife`), decode a coded file's tensors and bind them. `die` >= 0
 * (USE_CUDA builds): run on that GPU die, the weights uploaded; -1 (or PN_RIFE_OPS=cpu): on the host.
 *
 * @return  the model, or NULL with the reason in err
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_rife_model *pn_rife_model_open(const char *path, int die, char *err, size_t err_cap);
void pn_rife_model_close(pn_rife_model *m);

/** Last request's seconds per frame (0 = none yet), frames made since the open, and whether a request runs. */
void pn_rife_model_stats(pn_rife_model *m, double *s_per_frame_last, uint64_t *frames_total, int *busy);

/** The op table the model runs on. */
const struct pn_rife_ops *pn_rife_model_ops(const pn_rife_model *m);

/** 1 when the weights and the net live on a die (the CUDA table), else 0. */
int pn_rife_model_on_die(const pn_rife_model *m);

/** Head features computed since the open (each new keyframe content costs one). */
uint64_t pn_rife_model_heads(pn_rife_model *m);

#ifdef __cplusplus
}
#endif

#endif /* PN_MODELS_RIFE_MODEL_H */
