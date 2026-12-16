/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_snapshot.h
 * @brief  Qwen4 sequence snapshots: a byte container both forwards fill (CPU reference, K80).
 *
 * Two kinds:
 *   - RECURRENT (a checkpoint): what cannot be rewound by lowering the position: every GDN
 *     layer's conv + delta-rule state, the PLE conv history and n-gram context, and on the K80
 *     the indexer raw-key ring, the PLE input ring and (Q4 / Q8W KV) the fp16 sink + window
 *     ring. Restored over a sequence that still holds rows [0, pos) (K / V, indexer keys, pooled
 *     keys are position-indexed, so the rows past pos are just rewritten by the next prefill).
 *     The prefix cache's system-prefix and turn tiers.
 *   - FULL: the checkpoint plus every QSA layer's rows [0, pos) (K, V, indexer raw keys, the
 *     pooled keys of the completed blocks), K / V as the cache stores them (fp32, f16, Q8_0, the
 *     Q4 / Q8W body). Restored into an empty sequence. Session export.
 *
 * A snapshot is the forward's own layout (segments in a fixed order, each size-checked on
 * restore) tagged with a layout key (forward kind, dims, rank split, indexer precision, KV
 * format with its sink / window). A restore refuses another layout, so a CPU snapshot never
 * lands in a K80 sequence, nor a q8w image in an f16 one.
 *
 * @status Container + blob (magic "PNQ4"); the forwards' take / put are in qwen4exp_forward.c
 *         and qwen4exp_cuda_snapshot.c.
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_SNAPSHOT_H
#define PN_QWEN4EXP_SNAPSHOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PN_QWEN4EXP_SNAP_RECURRENT = 1,
    PN_QWEN4EXP_SNAP_FULL = 2,
} pn_qwen4exp_snap_kind;

/** Opaque snapshot. */
typedef struct pn_qwen4exp_snap pn_qwen4exp_snap;

/** Sequential reader over a snapshot's segments. */
typedef struct {
    const pn_qwen4exp_snap *snap;
    size_t at;
} pn_qwen4exp_snap_reader;

/**
 * An empty snapshot of `kind` at position `pos` for a sequence of layout `layout`.
 *
 * @return  The snapshot (pn_qwen4exp_snap_free), or NULL on OOM
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_snap *pn_qwen4exp_snap_new(pn_qwen4exp_snap_kind kind, int pos, uint64_t layout);

/** Free a snapshot. NULL-safe. */
void pn_qwen4exp_snap_free(pn_qwen4exp_snap *s);

/** Storage other than malloc (the K80's page-locked host memory): alloc returns NULL to fall back
 *  to malloc; release frees what alloc returned. ud is passed to both. */
typedef struct {
    void *(*alloc)(void *ud, size_t bytes);
    void (*release)(void *ud, void *p);
    void *ud;
} pn_qwen4exp_snap_mem;

/**
 * Take the snapshot's storage from `mem` from now on (the current bytes move on the next resize).
 * The caller keeps `mem` alive, and the memory it hands out usable, until the snapshot is freed.
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
void pn_qwen4exp_snap_set_mem(pn_qwen4exp_snap *s, const pn_qwen4exp_snap_mem *mem);

/**
 * Empty the snapshot for a new take of `kind` at `pos` / `layout`, keeping its storage (and its
 * mem), so a checkpoint retaken every turn allocates once. The tag is cleared.
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
void pn_qwen4exp_snap_rewind(pn_qwen4exp_snap *s, pn_qwen4exp_snap_kind kind, int pos,
                             uint64_t layout);

/**
 * Append a segment of n bytes and return where to write it (valid until the next append).
 *
 * @return  The segment's bytes, or NULL on OOM
 *
 * Thread-safe: no (the snapshot). Reentrant: yes. Signal-safe: no
 */
void *pn_qwen4exp_snap_reserve(pn_qwen4exp_snap *s, size_t n);

/**
 * Size the storage for `bytes` more of segment data (each segment counts 8 bytes of size header
 * plus its bytes), so appends up to that total never reallocate. Optional: without it the
 * storage doubles as it grows.
 *
 * @return  0, or -1 (host admission refused, OOM)
 *
 * Thread-safe: no. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_snap_expect(pn_qwen4exp_snap *s, size_t bytes);

/** Append a copy of n bytes at src. 0, or -1 on OOM. */
int pn_qwen4exp_snap_append(pn_qwen4exp_snap *s, const void *src, size_t n);

/** Start reading s's segments in order. */
void pn_qwen4exp_snap_read_begin(pn_qwen4exp_snap_reader *r, const pn_qwen4exp_snap *s);

/**
 * The next segment, which must be exactly n bytes.
 *
 * @return  Its bytes, or NULL when there is none or its size is not n
 *
 * Thread-safe: yes (reads only). Reentrant: yes. Signal-safe: yes
 */
const void *pn_qwen4exp_snap_next(pn_qwen4exp_snap_reader *r, size_t n);

/** True when every segment has been read. */
int pn_qwen4exp_snap_read_done(const pn_qwen4exp_snap_reader *r);

pn_qwen4exp_snap_kind pn_qwen4exp_snap_kind_of(const pn_qwen4exp_snap *s);
int pn_qwen4exp_snap_pos(const pn_qwen4exp_snap *s);          /* -1 for NULL */
uint64_t pn_qwen4exp_snap_layout(const pn_qwen4exp_snap *s);
size_t pn_qwen4exp_snap_bytes(const pn_qwen4exp_snap *s);     /* the segments' total */

/** The owner's tag (not serialized): the serve stores which sequence a checkpoint belongs to. */
void pn_qwen4exp_snap_set_tag(pn_qwen4exp_snap *s, uint64_t tag);
uint64_t pn_qwen4exp_snap_tag(const pn_qwen4exp_snap *s);

/**
 * Layout key: a 64-bit FNV-1a over n ints (the forward kind, dims, rank split, precision).
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
uint64_t pn_qwen4exp_snap_layout_key(const int *fields, int n);

/**
 * Blob: "PNQ4", version, kind, pos, layout, weights_version, segment bytes (little-endian, as
 * stored). Only a FULL snapshot is serialized (a checkpoint depends on rows the sequence holds).
 *
 * @return  0 (owned *bytes_out, free()), or -1 (a checkpoint, OOM)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_qwen4exp_snap_serialize(const pn_qwen4exp_snap *s, uint64_t weights_version,
                               unsigned char **bytes_out, size_t *len_out);

/**
 * Parse a blob (every segment size walked and bounded by len).
 *
 * @return  The snapshot, or NULL (another magic or version, truncated, a bad segment)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_snap *pn_qwen4exp_snap_deserialize(const unsigned char *bytes, size_t len,
                                               uint64_t *weights_version_out);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_SNAPSHOT_H */
