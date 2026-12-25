/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rife_convert.h
 * @brief  RIFE 4.25 `flownet.pkl` (a torch.save zip of the state_dict) -> one f32 GGUF, arch `rife`.
 *
 * The pickle is read in foundry's strict mode (pth/pth.h: a plain state_dict only). Every tensor must
 * be f32 and match rife_arch.h by name (after dropping a `module.` prefix) and shape; the GGUF holds
 * them in rife_arch.h order, bytes as stored, dims in GGUF order. Metadata: `rife.version`,
 * `rife.scale_list`, `rife.block_channels`, `rife.pad_to` and the source's sha256. Deterministic.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_RIFE_CONVERT_H
#define PN_RIFE_CONVERT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Convert `pkl` to `out`. Prints the source and output sha256 on stdout.
 *
 * @return  0, or -1 with the reason in err
 *
 * Thread-safe: yes (no shared state). Reentrant: yes. Signal-safe: no
 */
int pn_rife_convert(const char *pkl, const char *out, char *err, size_t err_cap);

/** `moltra-convert rife <flownet.pkl> <out.gguf>`: argv[0] is "rife". Exit status 0, 1 or 2. */
int pn_rife_convert_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* PN_RIFE_CONVERT_H */
