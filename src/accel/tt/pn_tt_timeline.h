/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline.h
 * @brief The per-descriptor CARD TIMELINE, host half: `PN_TT_TIMELINE=<file>` (off by
 *        default) arms a window of decode units, logs every descriptor staged in it, reads
 *        every core's stamp ring once at the end, joins and writes `<file>` (TSV, one row a
 *        descriptor) and `<file>.summary.txt` (also printed).
 *
 * The card half is foundry's FT_TIMELINE build of the resident kernels
 * (resident_queue_protocol.h), loaded by pointing `PN_TT_PROGRAM_DIR` at the program set
 * tt/tools/check_timeline_program_gates.sh builds. With the shipped images every core reads
 * back without the timeline magic and the summary says so (RED), never zeros.
 *
 * Knobs (read once): PN_TT_TIMELINE=<file>; PN_TT_TIMELINE_FROM=<unit> (default 3; a unit is
 * one plain decode forward or one speculative cycle, counted from 1 by
 * pn_tt_timeline_boundary()); PN_TT_TIMELINE_COUNT=<units> (default 1);
 * PN_TT_TIMELINE_CONTROL=<us> (0 = off): after the window, while still armed, one DELAY of
 * that length on matmul member 0, host-timed, which the summary must show at that length;
 * PN_TT_TIMELINE_HZ (default 1.35e9); PN_TT_TIMELINE_ALIGN=auto|raw|broadcast;
 * PN_TT_TIMELINE_UNINSTRUMENTED=<families> (default "puller"): families with no timeline
 * build, whose cores are listed rather than RED.
 *
 * The window is armed and read only at unit boundaries with the dispatch quiet (no stream,
 * no replay, no recording), so nothing the host staged before the arm runs inside it; a
 * descriptor that did anyway shows up as a count mismatch (RED), not as a wrong number.
 *
 * @status Complete; card-checked on Qwen3.8 (Nex-n2 qwen38_tt_usable/s3_timeline).
 * @issues None
 * @todo None
 */
#ifndef PANTHEON_PN_TT_TIMELINE_H
#define PANTHEON_PN_TT_TIMELINE_H

#ifdef USE_TT

#include <stdbool.h>
#include <stdint.h>

#include "pn_tt_device.h"
#include "pn_tt_timeline_join.h" /* PN_TT_TL_LAYER_* */
#include "tt/ft_tt_queue.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * `ft_tt_queue_stage()`, and when the timeline is on, note what was staged.
 * @param family      the residency's name ("eltwise", "matmul m3"); copied
 * @param parameters  the descriptor's 16-word parameter block if the caller holds it (labels
 *                    eltwise function / matmul shape), else NULL (read back from L1 at the end)
 * @return            ft_tt_queue_stage()'s code
 * Thread-safe: no    Reentrant: no    Signal-safe: no
 */
int pn_tt_timeline_queue_stage(const ft_tt_noc_access *noc, ft_tt_queue *queue,
                               ft_tt_queue_descriptor *descriptors, uint32_t count,
                               const char *family, const uint32_t *parameters);

/**
 * Zero both processors' timeline headers on core (x, y) before a resident kernel launches
 * there. A core lent to another family (prefill LEND) keeps that image's header otherwise,
 * and a shipped image that never writes its own (gdn/brisc in the timeline set) would then
 * read as present but never armed: RED. A no-op when the timeline is off or a window is armed.
 * @return FT_TT_OK, or the NoC write's code
 * Thread-safe: no    Reentrant: no    Signal-safe: no
 */
int pn_tt_timeline_clear_headers(const ft_tt_noc_access *noc, uint16_t x, uint16_t y);

/** Label what is staged from now on: the model phase ("plain", "verify", "mtp").
 *  Thread-safe: no    Reentrant: no    Signal-safe: no */
void pn_tt_timeline_phase(const char *phase);

/** Label what is staged from now on: layer (>= 0 or PN_TT_TL_LAYER_*), kind 'a'/'s'/'-'.
 *  Thread-safe: no    Reentrant: no    Signal-safe: no */
void pn_tt_timeline_layer(int layer, char kind);

/** The start of one decode unit (`kind` "plain" or "cycle"): arms at unit FROM, finishes at
 *  FROM + COUNT. Thread-safe: no    Reentrant: no    Signal-safe: no */
void pn_tt_timeline_boundary(pn_tt_device *device, const char *kind);

/** End of run: finish a window still open (fewer units ran than asked). No-op otherwise.
 *  Thread-safe: no    Reentrant: no    Signal-safe: no */
void pn_tt_timeline_finish(pn_tt_device *device);

#ifdef __cplusplus
}
#endif

#endif /* USE_TT */
#endif /* PANTHEON_PN_TT_TIMELINE_H */
