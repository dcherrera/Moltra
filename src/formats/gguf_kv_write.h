/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_kv_write.h
 * @brief  Typed GGUF metadata appends (any scalar, bool, arrays) onto foundry's
 *         ft_gguf_kv_buffer, for files written with ft_gguf_write_file.
 *
 * foundry's writer appends u32 / u64 / f32 / string only; Qwen4 files also carry bool,
 * int32, uint16 and array keys (rope sections, recurrent layers, PLE hash constants).
 * Same encoding and the same sticky `failed` flag as foundry's appends. Values are copied
 * in host byte order: little-endian hosts only, as GGUF is.
 *
 * @status None
 * @issues None
 * @todo   - Move into foundry ft_gguf_write when it takes arrays.
 */
#ifndef PN_GGUF_KV_WRITE_H
#define PN_GGUF_KV_WRITE_H

#include <stdbool.h>
#include <stdint.h>

#include "tt/convert/ft_gguf_write.h"

#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Append one scalar of `type` (UINT8..INT32, FLOAT32, BOOL as one byte, UINT64, INT64,
 * FLOAT64) read from `value`.
 *
 * @return  0, or -1 on NULL args, a non-scalar type, or a failed (sticky) buffer
 *
 * Thread-safe: no (the buffer). Reentrant: yes. Signal-safe: no
 */
int pn_gguf_kv_add_scalar(ft_gguf_kv_buffer *kv, const char *key, pn_gguf_type type,
                          const void *value);

/** Append a bool. Same contract as pn_gguf_kv_add_scalar. */
int pn_gguf_kv_add_bool(ft_gguf_kv_buffer *kv, const char *key, bool value);

/**
 * Append an array of `n` scalars of `elem_type` copied from `data` (bool = 1 byte each).
 *
 * @return  0, or -1 on NULL args, a non-scalar elem_type, or a failed (sticky) buffer
 *
 * Thread-safe: no (the buffer). Reentrant: yes. Signal-safe: no
 */
int pn_gguf_kv_add_arr(ft_gguf_kv_buffer *kv, const char *key, pn_gguf_type elem_type,
                       const void *data, uint64_t n);

/**
 * Append an array of `n` strings.
 *
 * @return  0, or -1 on NULL args (or a NULL element) or a failed (sticky) buffer
 *
 * Thread-safe: no (the buffer). Reentrant: yes. Signal-safe: no
 */
int pn_gguf_kv_add_arr_str(ft_gguf_kv_buffer *kv, const char *key, const char *const *strs,
                           uint64_t n);

#ifdef __cplusplus
}
#endif

#endif /* PN_GGUF_KV_WRITE_H */
