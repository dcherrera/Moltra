/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_release_tiny.h
 * @brief  The tiny inkling2_loop model in the RELEASE's format (Inkling 2 Mini on p150, plan 3.3):
 *         a template GGUF (inkling2_tiny.h, release shape: expert ff 64, gate rank 32, bf16-exact
 *         values) and a release-named safetensors holding the same values: every BF16 matmul, the
 *         embedding, the head and the checked small tensors (norms as BF16; router bias and residual
 *         queries F32), plus seeded experts: layers [0, INKLING2_RELEASE_TINY_NVFP4_LAYERS) NVFP4
 *         (codes, e4m3 scales, amax, denominator), the rest MXFP8 (e4m3 incl. subnormals, ue8m0).
 *         foundry's ft_tt_release_convert / ft_tt_release_gguf take it from there.
 */
#ifndef PN_TEST_INKLING2_RELEASE_TINY_H
#define PN_TEST_INKLING2_RELEASE_TINY_H

#define INKLING2_RELEASE_TINY_NVFP4_LAYERS 6

/** Write both files. 0 or -1. */
int inkling2_release_tiny_write(const char *template_gguf, const char *release_safetensors);

#endif /* PN_TEST_INKLING2_RELEASE_TINY_H */
