/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gguf_ingot.h
 * @brief  A GGUF stored as a foundry .ingot (a coded GGUF), opened as a GGUF that decodes its
 *         tensors at load: the weights a Pantheon Local box keeps coded (files[].ingot.keep).
 *
 * The .ingot's stored GGUF header is parsed as the GGUF's own (keys, tensor table), at the start
 * of an anonymous reservation of the GGUF's size, so `file->data + offset` is where each tensor
 * would be in the GGUF. Tensor bytes are PROT_NONE (a read faults) until pn_gguf_acquire decodes
 * them in place: each tensor is one .ingot entry at its source offset, decoded with its hash
 * checked. pn_gguf_release gives the memory back and makes the bytes fault again. A loader that
 * uploads layer by layer acquires a layer, uploads it, releases it: host memory holds one layer.
 *
 * The decode step is replaceable: a loader that decodes on the device (Ingot on the K80) either
 * sets a decoder (pn_gguf_set_decoder: acquire then decodes there, into the same host bytes, the
 * hash still checked here) or reads a tensor's coded payload with pn_gguf_coded_payload and never
 * acquires it.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef PN_GGUF_INGOT_H
#define PN_GGUF_INGOT_H

#include <stdbool.h>
#include <stdint.h>

#include "gguf.h"
#include "ingot/container/ingot_format.h"
#include "ingot/container/ingot_reader.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Is `path` a .ingot whose source is a GGUF? Reads the magic, version and header only.
 * @return 1 yes, 0 no (not a .ingot, or a .ingot of another kind), -1 unreadable
 * Thread-safe: yes   Reentrant: yes   Signal-safe: no
 */
int pn_gguf_ingot_probe(const char *path);

/**
 * Open a GGUF, or a coded GGUF (a .ingot of a GGUF, found by magic). A coded GGUF's metadata and
 * tensor table are ready at once; its tensor bytes need pn_gguf_acquire.
 * @return the file (pn_gguf_close), or NULL (stderr says why)
 * Thread-safe: yes   Reentrant: yes   Signal-safe: no
 */
pn_gguf_file *pn_gguf_open_any(const char *path);

/** Whether `file` decodes its tensors at load (opened from a .ingot). */
bool pn_gguf_is_coded(const pn_gguf_file *file);

/**
 * A coded file's reader (its directory and payloads; the decode fn's entries point into it), or
 * NULL for a plain GGUF. A die decoder that decodes whole groups of entries (match tensors and
 * their sources) finds them here. Valid until pn_gguf_close.
 */
const ingot_reader *pn_gguf_coded_reader(const pn_gguf_file *file);

/** Picks tensors by name; NULL picks every tensor. */
typedef bool (*pn_gguf_tensor_pick)(const char *name, void *ctx);

enum { PN_GGUF_MAX_LANES = 8 };

/**
 * A decode step for pn_gguf_acquire: decode entry e (its payload, frame first) into dst
 * (e->source_size bytes), on lane `lane` (0 .. lanes - 1; one call per lane at a time, the lanes
 * at once).
 * @return 0, -INGOT_EUNSUPPORTED (acquire decodes it on the CPU instead), or another -INGOT_*
 *         (the tensor fails: acquire fails)
 */
typedef int (*pn_gguf_decode_fn)(void *ctx, int lane, const ingot_entry *e,
                                 const uint8_t *payload, uint64_t size, uint8_t *dst);

/**
 * Route acquire's decodes through fn on `lanes` threads (1 .. PN_GGUF_MAX_LANES; NULL fn: the CPU
 * decoder only). The lanes share each acquire's tensors; acquire checks each decoded tensor's
 * hash whichever decoder ran, and decodes what fn does not take on the CPU after the lanes end.
 * A plain GGUF: nothing to do.
 *
 * Thread-safe: no (the file's tensor state)   Reentrant: yes   Signal-safe: yes
 */
void pn_gguf_set_decoder(pn_gguf_file *file, pn_gguf_decode_fn fn, void *ctx, int lanes);

/**
 * Decode the picked tensors in place (each once; a tensor already acquired is kept): through the
 * set decoder's lanes if any, then the CPU's share in one ingot_reader_decode_many call with
 * `threads` decode threads (across tensors as well as inside them). A plain GGUF: nothing to do,
 * unless it is a lazy view (gguf.h `lazy`), whose picked tensors are written now.
 * @return 0, or -1 (a tensor failed its hash or its decode; stderr names it; tensors the set
 *         decoder finished stay acquired, none of the CPU's share is)
 * Thread-safe: no (the file's tensor state)   Reentrant: yes   Signal-safe: no
 */
int pn_gguf_acquire(pn_gguf_file *file, pn_gguf_tensor_pick pick, void *ctx, int threads);

/**
 * Give back the picked tensors' memory: their bytes read as faults again. Pages a tensor shares
 * with a neighbour stay mapped (the neighbour may be acquired). A plain GGUF: the file pages wholly
 * inside each picked tensor are dropped (from the page cache too); a later read faults them back
 * from the file, the same bytes. A lazy view's picked tensors are written again by the next acquire.
 * Thread-safe: no   Reentrant: yes   Signal-safe: no
 */
void pn_gguf_release(pn_gguf_file *file, pn_gguf_tensor_pick pick, void *ctx);

/**
 * A coded GGUF tensor's .ingot entry and payload (frame first), for a decoder of its own.
 * @return the payload in the .ingot's mapping (valid until pn_gguf_close), or NULL (a plain GGUF,
 *         or no such tensor)
 * Thread-safe: yes   Reentrant: yes   Signal-safe: yes
 */
const uint8_t *pn_gguf_coded_payload(const pn_gguf_file *file, const char *name,
                                     const ingot_entry **entry, uint64_t *size);

#ifdef __cplusplus
}
#endif

#endif /* PN_GGUF_INGOT_H */
