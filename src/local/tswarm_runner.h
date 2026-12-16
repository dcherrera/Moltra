/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   tswarm_runner.h
 * @brief  Peer-to-peer downloads through TensorSwarm (`tswarm`, a separate program) run as a
 *         child process, as curl is (curl_runner.h): fork + execv with a fixed argument vector
 *         built from validated catalog fields, never a shell string. The child holds every
 *         network-facing parser; the box re-checks the file's sha256 itself before it moves the
 *         file into place (downloader.c). LAN only (BEP 14 local discovery) unless the public
 *         Mainline DHT is turned on.
 *
 * @status None
 * @issues None
 * @todo   None
 */

#ifndef PN_LOCAL_TSWARM_RUNNER_H
#define PN_LOCAL_TSWARM_RUNNER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "catalog_manifest.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_TSWARM_CAP_MAX 16

/* P2P settings (`pantheon local --p2p ...`). Off unless `tswarm` is set. */
typedef struct {
    char tswarm[512];                 /* absolute path of the tswarm binary; "" = P2P off */
    char state_dir[1024];             /* tswarm --state-dir (dht.dat, bad roots) */
    bool public_dht;                  /* also the public Mainline DHT; false = LAN only */
    bool seed;                        /* seed installed catalog files (tswarm_seeder.h) */
    int  port;                        /* seeder listen port (TCP + uTP); 0 = tswarm's 6881 */
    int  lsd_port;                    /* local discovery group port; 0 = BEP 14's 6771 (tests) */
    char max_upload_rate[PN_TSWARM_CAP_MAX];    /* tswarm sizes ("500K", "2M"); "" = unlimited */
    char max_download_rate[PN_TSWARM_CAP_MAX];
    char monthly_upload[PN_TSWARM_CAP_MAX];
    char seed_hours[PN_TSWARM_CAP_MAX];         /* "A-B" hours of the day; "" = always */
} pn_tswarm_cfg;

/* What a finished `tswarm get` reported. */
typedef struct {
    uint64_t from_peers, from_web;
} pn_tswarm_report;

/* Called with the bytes verified so far (from the child's progress lines). */
typedef void (*pn_tswarm_progress_fn)(void *user, uint64_t verified_bytes);

/**
 * Find `tswarm` on PATH.
 * @return 0 with the absolute path in out, or -1 when it is not installed
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_tswarm_find(char *out, size_t cap);

/**
 * Whether a cap value is a plain tswarm size or hour range: [0-9.KMGkmg-], 1..15 chars.
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
bool pn_tswarm_cap_valid(const char *value);

/**
 * Fetch file f to out_path with `tswarm get` (its partial state in <out_path>.part and
 * <out_path>.part.state). Peers come from local discovery (and the DHT when public_dht);
 * web_url, when given, is a web seed for the same bytes; NULL = peers only, so the call
 * fails at once when no peer holds the file. The child checks every piece against
 * f->root and the whole file against f->sha256; the caller checks the sha256 again.
 *
 * @param protocols  curl --proto value for the web seed (PN_CURL_PROTOCOLS_*)
 * @return 0 with the file at out_path, or -1 with the child's reason in err
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
int pn_tswarm_get(const pn_tswarm_cfg *cfg, const pn_cat_file *f, const char *web_url,
                  const char *protocols, const char *out_path, pn_tswarm_progress_fn on_progress,
                  void *user, pn_tswarm_report *report, char *err, size_t errlen);

/**
 * Append the discovery and state options every tswarm child takes (--state-dir, --no-dht
 * when LAN only, --lsd-port) to argv at *n, keeping room for the terminator.
 * @return 0, or -1 when argv is full
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: yes
 */
int pn_tswarm_discovery_args(const pn_tswarm_cfg *cfg, char **argv, int *n, int cap,
                             char *lsd_port_buf, size_t lsd_port_cap);

#ifdef __cplusplus
}
#endif

#endif /* PN_LOCAL_TSWARM_RUNNER_H */
