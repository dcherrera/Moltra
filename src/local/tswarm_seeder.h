/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tswarm_seeder.h
 * @brief  Seed the box's installed catalog files to other boxes through TensorSwarm: one
 *         long-running `tswarm seed <store> --file ...` child under the caps of the P2P
 *         settings (tswarm_runner.h), LAN only unless the public DHT is on. A thread rescans
 *         the store against the accepted catalog and restarts the child when the set of
 *         installed files changes (an install, an uninstall, a new catalog) or when the child
 *         died. The child runs at a lower CPU priority (it hashes every file it serves when it
 *         starts) and writes its output to <p2p state dir>/seed.log.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#ifndef PN_LOCAL_TSWARM_SEEDER_H
#define PN_LOCAL_TSWARM_SEEDER_H

#include "catalog_manifest.h"
#include "tswarm_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_TSWARM_SEED_SCAN_MS 30000   /* store rescans; PN_LOCAL_SEED_SCAN_MS overrides (tests) */
#define PN_TSWARM_SEED_MAX_FILES (PN_CAT_MAX_MODELS * PN_CAT_MAX_FILES)

typedef struct pn_tswarm_seeder pn_tswarm_seeder;

/* A heap copy of the accepted catalog (the seeder frees it), or NULL when there is none. */
typedef pn_catalog_manifest *(*pn_tswarm_catalog_fn)(void *ctx);

/**
 * Start seeding (cfg is copied). Needs cfg->tswarm and cfg->seed; each scan reads the catalog
 * through catalog_fn(ctx) (pn_catalog_snapshot in the box), which must stay valid until stop.
 * @return the seeder, or NULL (P2P or seeding off, or out of memory)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_tswarm_seeder *pn_tswarm_seeder_start(const pn_tswarm_cfg *cfg, const char *store_dir,
                                         pn_tswarm_catalog_fn catalog_fn, void *ctx);

/** Stop the child (SIGTERM, then reap) and the thread, and free. NULL-safe. Thread-safe: no. */
void pn_tswarm_seeder_stop(pn_tswarm_seeder *s);

/**
 * The installed files of the catalog: store paths of every catalog file at its final name
 * and size, sorted, without duplicates. Kept `.ingot` extras are not listed (no catalog
 * hash names their bytes).
 * @return the count (at most cap)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_tswarm_installed_files(const char *store_dir, const pn_catalog_manifest *catalog,
                              char (*paths)[1024], int cap);

#ifdef __cplusplus
}
#endif

#endif /* PN_LOCAL_TSWARM_SEEDER_H */
