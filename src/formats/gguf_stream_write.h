/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_stream_write.h
 * @brief  Streaming GGUF v3 writer: header and tensor table first, then each tensor's bytes
 *         appended in table order (any number of writes per tensor), 32-byte aligned.
 *
 * For files whose tensors do not fit in memory (a 60 GB model): foundry's ft_gguf_write_file
 * needs every tensor's data up front. Metadata is a foundry ft_gguf_kv_buffer.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_GGUF_STREAM_WRITE_H
#define PN_GGUF_STREAM_WRITE_H

#include <stddef.h>
#include <stdint.h>

#include "tt/convert/ft_gguf_write.h"

#include "gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

/** One tensor of the table: name (copied), GGUF-order dims, storage type. */
typedef struct {
    const char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    pn_gguf_quant type;
} pn_gguf_stream_tensor;

/** Opaque streaming writer. */
typedef struct pn_gguf_stream pn_gguf_stream;

/**
 * Create `path` and write the header, metadata and tensor table.
 *
 * @return  Writer, or NULL (stderr) on I/O error, a type of unknown size, or a row length
 *          that is not whole blocks
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_gguf_stream *pn_gguf_stream_open(const char *path, const ft_gguf_kv_buffer *kv,
                                    const pn_gguf_stream_tensor *tensors, uint64_t n);

/**
 * Append bytes to the current tensor; moving to the next tensor (with padding) happens when
 * one is complete. A write may not cross a tensor boundary.
 *
 * @return  0, or -1 (stderr) on I/O error or a write past the current tensor's size
 *
 * Thread-safe: no (the writer). Reentrant: yes. Signal-safe: no
 */
int pn_gguf_stream_write(pn_gguf_stream *w, const void *data, size_t bytes);

/** Bytes the current tensor still expects (0 once all are written). */
uint64_t pn_gguf_stream_remaining(const pn_gguf_stream *w);

/**
 * Finish: every tensor must be complete. Closes the file and frees the writer.
 *
 * @return  0, or -1 (stderr) when tensors are missing bytes or on I/O error
 *
 * Thread-safe: no (the writer). Reentrant: yes. Signal-safe: no
 */
int pn_gguf_stream_close(pn_gguf_stream *w);

#ifdef __cplusplus
}
#endif

#endif /* PN_GGUF_STREAM_WRITE_H */
