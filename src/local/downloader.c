/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   downloader.c
 * @brief  Implementation of download + verify (see downloader.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "downloader.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <unistd.h>

#include "curl_runner.h"
#include "ingot_fetch.h"
#include "model_store.h"
#include "sha256.h"

/* Hash the part file and compare with the catalog's sha256. */
static int verify_part(const char *part, const pn_cat_file *f, char *err, size_t errlen)
{
    uint8_t digest[PN_SHA256_LEN];
    char hex[PN_SHA256_HEX_LEN + 1];

    if (pn_sha256_file(part, digest) != 0) {
        snprintf(err, errlen, "cannot read %s to verify it", part);
        return -1;
    }
    pn_hex_encode(digest, sizeof(digest), hex);
    if (strcmp(hex, f->sha256) != 0) {
        snprintf(err, errlen, "sha256 mismatch for %s (got %.12s..., catalog %.12s...): deleted",
                 f->filename, hex, f->sha256);
        return -1;
    }
    return 0;
}

static int move_into_place(const char *part, const char *final, char *err, size_t errlen)
{
    if (rename(part, final) != 0) {
        snprintf(err, errlen, "cannot move %s into place", part);
        return -1;
    }
    return 0;
}

/* Whether to fetch the file's .ingot: it has one, a delta's base is installed (its path in
 * `base`, else ""), and the .ingot is smaller than what resuming the whole file from the
 * `have` bytes of its part file still needs. */
static bool ingot_wanted(const pn_download_cfg *cfg, const pn_cat_file *f, uint64_t have,
                         char *base, size_t cap)
{
    base[0] = '\0';
    if (!f->ingot.present || f->ingot.size >= f->size - have)
        return false;
    if (!f->ingot.base_sha256[0] ||
        pn_model_store_find_sha256(cfg->store_dir, cfg->catalog, f->ingot.base_sha256, base,
                                   cap) == 0)
        return true;
    fprintf(stderr, "local: %s: base %.12s... of %s is not installed; downloading the whole "
            "file\n", f->filename, f->ingot.base_sha256, f->ingot.filename);
    return false;
}

/* Progress of a `tswarm get`, forwarded to the caller's on_bytes. */
typedef struct {
    const pn_download_cfg *cfg;
    void                  *user;
} p2p_progress;

static void forward_p2p_bytes(void *ctx, uint64_t bytes)
{
    p2p_progress *p = ctx;
    if (p->cfg->on_bytes)
        p->cfg->on_bytes(p->user, bytes);
}

static bool p2p_on(const pn_download_cfg *cfg, const pn_cat_file *f)
{
    return cfg->p2p && cfg->p2p->tswarm[0] && f->root[0];
}

/* What a failed `tswarm get` left: dropped, so the fallback download has the disk. */
static void drop_p2p_parts(const char *out)
{
    char path[1200];

    snprintf(path, sizeof(path), "%s.part", out);
    unlink(path);
    snprintf(path, sizeof(path), "%s.part.state", out);
    unlink(path);
    unlink(out);
}

/* `tswarm get` into <final>.tswarm (the HF URL as web seed unless peers_only), re-hashed
 * here (the child is not trusted for the final check), then moved into place.
 * @return 0, or -1 when the caller should fall back (nothing of the attempt is left) */
static int fetch_p2p(const pn_download_cfg *cfg, const pn_cat_file *f, const char *final,
                     bool peers_only, pn_download_phase_fn on_phase, void *user)
{
    char out[1100], part[1200], url[1024], err[1200] = "";
    pn_tswarm_report rep;
    p2p_progress progress = { cfg, user };

    if (snprintf(out, sizeof(out), "%s.tswarm", final) >= (int)sizeof(out) ||
        pn_cat_file_url(cfg->base_url, f, url, sizeof(url)) != 0)
        return -1;
    snprintf(part, sizeof(part), "%s.part", out);
    if (pn_model_store_file_size(part) == 0 &&   /* else tswarm resumes it */
        pn_model_store_check_space(cfg->store_dir, f->size, err, sizeof(err)) != 0) {
        fprintf(stderr, "local: %s: %s\n", f->filename, err);
        return -1;
    }
    if (on_phase)
        on_phase(user, PN_DL_DOWNLOADING, part);
    if (cfg->on_bytes)
        cfg->on_bytes(user, 0);
    if (pn_tswarm_get(cfg->p2p, f, peers_only ? NULL : url, cfg->protocols, out,
                      forward_p2p_bytes, &progress, &rep, err, sizeof(err)) != 0) {
        fprintf(stderr, "local: %s; %s\n", err,
                peers_only ? "no LAN peer: the .ingot from HF" : "falling back to HF");
        drop_p2p_parts(out);
        return -1;
    }
    fprintf(stderr, "local: %s: tensorswarm: %llu bytes from peers, %llu from web seeds\n",
            f->filename, (unsigned long long)rep.from_peers, (unsigned long long)rep.from_web);
    if (on_phase)
        on_phase(user, PN_DL_VERIFYING, out);
    if (pn_model_store_file_size(out) != f->size || verify_part(out, f, err, sizeof(err)) != 0) {
        fprintf(stderr, "local: %s: tswarm output refused: %s; falling back to HF\n",
                f->filename, err[0] ? err : "wrong size");
        drop_p2p_parts(out);
        return -1;
    }
    if (move_into_place(out, final, err, sizeof(err)) != 0) {
        drop_p2p_parts(out);
        return -1;
    }
    return 0;
}

/* Fetch + decode the .ingot into the part file, then move it into place.
 * @return 0, PN_INGOT_EBASE (the caller downloads the whole file), or -1 */
static int fetch_ingot(const pn_download_cfg *cfg, const pn_cat_file *f, const char *base,
                       const char *part, const char *final, uint64_t have,
                       pn_download_phase_fn on_phase, void *user, char *err, size_t errlen)
{
    char url[1024];

    if (pn_cat_ingot_url(cfg->base_url, f, url, sizeof(url)) != 0) {
        snprintf(err, errlen, "URL too long");
        return -1;
    }
    if (pn_model_store_check_space(cfg->store_dir, f->size - have, err, errlen) != 0)
        return -1;
    pn_ingot_fetch_req req = { url, cfg->protocols, f->ingot.size, base[0] ? base : NULL, part,
                               f->sha256, f->size, NULL, 0 };
    if (on_phase)
        on_phase(user, PN_DL_DOWNLOADING, part);
    int rc = pn_ingot_fetch(&req, NULL, err, errlen);
    return rc != 0 ? rc : move_into_place(part, final, err, errlen);
}

/* files[].ingot.keep: the .ingot into its part (resumed from a cut run's bytes), checked by
 * decoding it in flight to a hash only, then moved to its stored name. No decoded copy. */
static int fetch_kept(const pn_download_cfg *cfg, const pn_cat_model *m, const pn_cat_file *f,
                      pn_download_phase_fn on_phase, void *user, char *err, size_t errlen)
{
    char final[1024], part[1100], url[1024];

    if (pn_model_store_stored_path(cfg->store_dir, m, f, final, sizeof(final)) != 0 ||
        pn_cat_ingot_url(cfg->base_url, f, url, sizeof(url)) != 0) {
        snprintf(err, errlen, "path too long");
        return -1;
    }
    if (pn_model_store_file_size(final) == f->ingot.size)
        return 0;
    snprintf(part, sizeof(part), "%s.part", final);
    uint64_t have = pn_model_store_file_size(part);
    have = have <= f->ingot.size ? have : 0;
    if (pn_model_store_check_space(cfg->store_dir, f->ingot.size - have, err, errlen) != 0)
        return -1;
    pn_ingot_fetch_req req = { url, cfg->protocols, f->ingot.size, NULL, NULL, f->sha256, f->size,
                               part, have };
    if (on_phase)
        on_phase(user, PN_DL_DOWNLOADING, part);
    int rc = pn_ingot_fetch(&req, NULL, err, errlen);
    return rc != 0 ? -1 : move_into_place(part, final, err, errlen);
}

/* The whole file: curl into the part file (resumed from `have`), size check, hash, move. */
static int fetch_whole(const pn_download_cfg *cfg, const pn_cat_file *f, const char *part,
                       const char *final, uint64_t have, pn_download_phase_fn on_phase,
                       void *user, char *err, size_t errlen)
{
    char url[1024], why[256];

    if (pn_cat_file_url(cfg->base_url, f, url, sizeof(url)) != 0) {
        snprintf(err, errlen, "URL too long");
        return -1;
    }
    if (pn_model_store_check_space(cfg->store_dir, f->size - have, err, errlen) != 0)
        return -1;
    if (have < f->size) {
        if (on_phase)
            on_phase(user, PN_DL_DOWNLOADING, part);
        int rc = pn_curl_download(url, part, cfg->protocols, have > 0, why, sizeof(why));
        if (rc != 0) {
            snprintf(err, errlen, "download of %s failed (curl %d): %s", f->filename, rc, why);
            return -1;
        }
    }
    if (pn_model_store_file_size(part) != f->size) {
        snprintf(err, errlen, "%s: got %llu bytes, catalog says %llu", f->filename,
                 (unsigned long long)pn_model_store_file_size(part),
                 (unsigned long long)f->size);
        return -1;
    }
    if (on_phase)
        on_phase(user, PN_DL_VERIFYING, part);
    if (verify_part(part, f, err, errlen) != 0) {
        unlink(part);
        return -1;
    }
    return move_into_place(part, final, err, errlen);
}

int pn_download_file(const pn_download_cfg *cfg, const pn_cat_model *m, const pn_cat_file *f,
                     pn_download_phase_fn on_phase, void *user, char *err, size_t errlen)
{
    char final[1024], part[1100], base[1024];

    if (pn_model_store_path(cfg->store_dir, m, f, final, sizeof(final)) != 0) {
        snprintf(err, errlen, "path too long");
        return -1;
    }
    if (pn_model_store_file_size(final) == f->size)
        return 0;   /* also a kept file's decoded copy from an older build */
    if (f->ingot.present && f->ingot.keep)
        return fetch_kept(cfg, m, f, on_phase, user, err, errlen);
    snprintf(part, sizeof(part), "%s.part", final);
    uint64_t have = pn_model_store_file_size(part);
    if (have > f->size) {
        unlink(part);
        have = 0;
    }
    bool use_ingot = ingot_wanted(cfg, f, have, base, sizeof(base));
    /* P2P first: LAN peers, plus HF as a web seed unless the .ingot moves fewer bytes. A
     * whole-file part of an earlier curl run resumes with curl instead. */
    if (have == 0 && p2p_on(cfg, f) && fetch_p2p(cfg, f, final, use_ingot, on_phase, user) == 0)
        return 0;
    if (use_ingot) {
        int rc = fetch_ingot(cfg, f, base, part, final, have, on_phase, user, err, errlen);
        if (rc != PN_INGOT_EBASE)
            return rc;
        fprintf(stderr, "local: %s; downloading the whole file\n", err);
        have = 0;
    }
    return fetch_whole(cfg, f, part, final, have, on_phase, user, err, errlen);
}
