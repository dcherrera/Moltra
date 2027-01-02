/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   model_store.c
 * @brief  Implementation of the model store (see model_store.h).
 *
 * @status None
 * @issues None
 * @todo   None
 */

#include "model_store.h"

#include <stdio.h>
#include <string.h>

#include <unistd.h>

#include <sys/stat.h>
#include <sys/statvfs.h>

int pn_model_store_path(const char *store_dir, const pn_cat_model *m, const pn_cat_file *f,
                        char *out, size_t cap)
{
    const char *dot = strrchr(f->filename, '.');
    const char *ext = dot && dot[1] ? dot + 1 : "bin";
    int n = snprintf(out, cap, "%s/%s-%.12s.%s", store_dir, m->id, f->sha256, ext);

    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

int pn_model_store_weights_path(const char *store_dir, const pn_cat_model *need, char *out,
                                size_t cap)
{
    const pn_cat_file *w = pn_cat_weights_file(need);

    if (!w)
        return -1;
    /* A kept .ingot (the Qwen4 trunk) loads as stored and decodes at load; a decoded copy an
     * older build installed loads as before. */
    if (w->ingot.present && w->ingot.keep &&
        pn_model_store_path(store_dir, need, w, out, cap) == 0 &&
        pn_model_store_file_size(out) == w->size)
        return 0;
    return pn_model_store_stored_path(store_dir, need, w, out, cap);
}

uint64_t pn_model_store_file_size(const char *path)
{
    struct stat sb;

    return stat(path, &sb) == 0 && S_ISREG(sb.st_mode) ? (uint64_t)sb.st_size : 0;
}

int pn_model_store_stored_path(const char *store_dir, const pn_cat_model *m,
                               const pn_cat_file *f, char *out, size_t cap)
{
    if (!f->ingot.present || !f->ingot.keep)
        return pn_model_store_path(store_dir, m, f, out, cap);
    int n = snprintf(out, cap, "%s/%s-%.12s.ingot", store_dir, m->id, f->sha256);
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}

uint64_t pn_model_store_stored_size(const pn_cat_file *f)
{
    return f->ingot.present && f->ingot.keep ? f->ingot.size : f->size;
}

/* The complete copy of `f` in the store: its stored form, or (a kept .ingot) the decoded file an
 * older build installed. 0 with the path, or -1 when neither is complete. */
static int present_path(const char *store_dir, const pn_cat_model *m, const pn_cat_file *f,
                        char *out, size_t cap)
{
    if (pn_model_store_stored_path(store_dir, m, f, out, cap) == 0 &&
        pn_model_store_file_size(out) == pn_model_store_stored_size(f))
        return 0;
    if (f->ingot.present && f->ingot.keep && pn_model_store_path(store_dir, m, f, out, cap) == 0 &&
        pn_model_store_file_size(out) == f->size)
        return 0;
    return -1;
}

bool pn_model_store_installed(const char *store_dir, const pn_cat_model *m)
{
    char path[1024];

    for (int i = 0; i < m->n_files; i++)
        if (present_path(store_dir, m, &m->files[i], path, sizeof(path)) != 0)
            return false;
    return m->n_files > 0;
}

uint64_t pn_model_store_download_bytes(const char *store_dir, const pn_catalog_manifest *catalog,
                                       const pn_cat_model *m)
{
    char path[1024];
    uint64_t total = 0;

    for (int i = 0; i < m->n_files; i++) {
        const pn_cat_file *f = &m->files[i];
        if (present_path(store_dir, m, f, path, sizeof(path)) == 0)
            continue;
        bool base = f->ingot.base_sha256[0] && catalog &&
                    pn_model_store_find_sha256(store_dir, catalog, f->ingot.base_sha256, path,
                                               sizeof(path)) == 0;
        total += pn_cat_file_download_bytes(f, base);
    }
    return total;
}

int pn_model_store_check_space(const char *store_dir, uint64_t need, char *reason, size_t cap)
{
    struct statvfs vfs;

    if (statvfs(store_dir, &vfs) != 0) {
        snprintf(reason, cap, "cannot read free space on %s", store_dir);
        return -1;
    }
    uint64_t have = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    if (have >= need + PN_STORE_MARGIN_BYTES)
        return 0;
    snprintf(reason, cap, "needs %.1f GB free on %s, has %.1f GB",
             (double)(need + PN_STORE_MARGIN_BYTES) / 1e9, store_dir, (double)have / 1e9);
    return -1;
}

/* Point `link` at `target` (a name in the same directory); atomic via temp + rename. */
static int link_atomically(const char *target, const char *link)
{
    char cur[1024], tmp[1100];
    ssize_t n = readlink(link, cur, sizeof(cur) - 1);

    if (n >= 0) {
        cur[n] = '\0';
        if (strcmp(cur, target) == 0)
            return 0;
    }
    snprintf(tmp, sizeof(tmp), "%s.link-tmp", link);
    unlink(tmp);
    if (symlink(target, tmp) != 0)
        return -1;
    if (rename(tmp, link) != 0) {
        unlink(tmp);
        return -1;
    }
    return 0;
}

/* `name` = <base>-<K>-of-<N>.gguf (five digits each): fill base, k, n. 1 on a match. */
static int shard_form(const char *name, char *base, size_t cap, int *k, int *n)
{
    size_t len = strlen(name);
    const size_t tail = strlen("-00001-of-00002.gguf");
    int kk, nn;

    if (len <= tail || len - tail >= cap ||
        sscanf(name + len - tail, "-%5d-of-%5d.gguf", &kk, &nn) != 2 ||
        strcmp(name + len - tail + 1 + 5 + 4 + 5, ".gguf") != 0)
        return 0;
    memcpy(base, name, len - tail);
    base[len - tail] = '\0';
    *k = kk;
    *n = nn;
    return 1;
}

/* The link suffix of `f` as a companion of a sharded weights file (<base>-00001-of-0000N.gguf):
 * its sibling shard K of N is ".shardKKKKK.gguf", `<base>-mtp.gguf` is ".mtp.gguf". NULL when
 * `f` is neither (or the weights file is not a first shard). */
static const char *shard_suffix(const char *weights, const char *file, char *buf, size_t cap)
{
    char wbase[160], fbase[160];
    int wk, wn, fk, fn;

    if (!shard_form(weights, wbase, sizeof(wbase), &wk, &wn) || wk != 1)
        return NULL;
    if (shard_form(file, fbase, sizeof(fbase), &fk, &fn) && fn == wn && fk > 1 &&
        strcmp(fbase, wbase) == 0) {
        snprintf(buf, cap, ".shard%05d.gguf", fk);
        return buf;
    }
    char mtp[sizeof(wbase) + sizeof("-mtp.gguf")];   /* never cut: a cut name could match another file */
    snprintf(mtp, sizeof(mtp), "%s-mtp.gguf", wbase);
    return strcmp(file, mtp) == 0 ? ".mtp.gguf" : NULL;
}

int pn_model_store_engram_path(const char *weights_path, char *out, size_t cap)
{
    size_t n = strlen(weights_path), ext = 0;
    int w;

    /* The weights as a GGUF, or as the kept .ingot (both `<id>-<sha12>.<ext>`). */
    if (n > 5 && strcmp(weights_path + n - 5, ".gguf") == 0)
        ext = 5;
    else if (n > 6 && strcmp(weights_path + n - 6, ".ingot") == 0)
        ext = 6;
    if (ext == 0)
        return -1;
    w = snprintf(out, cap, "%.*s.shard00002.gguf", (int)(n - ext), weights_path);
    return (w < 0 || (size_t)w >= cap || access(out, R_OK) != 0) ? -1 : 0;
}

int pn_model_store_link_companions(const char *store_dir, const pn_cat_model *m, char *err,
                                   size_t errlen)
{
    const pn_cat_file *w = pn_cat_weights_file(m);
    const char *dot = w ? strrchr(w->filename, '.') : NULL;
    size_t stem = dot ? (size_t)(dot - w->filename) : 0;
    char wpath[1024], fpath[1024], link[1024];

    if (!w || stem == 0 || pn_model_store_path(store_dir, m, w, wpath, sizeof(wpath)) != 0) {
        snprintf(err, errlen, "no weights file to link companions to");
        return -1;
    }
    for (int i = 0; i < m->n_files; i++) {
        const pn_cat_file *f = &m->files[i];
        char sbuf[24];
        const char *rest = NULL;
        if (f == w)
            continue;
        if (strncmp(f->filename, w->filename, stem) == 0 && f->filename[stem] == '.')
            rest = f->filename + stem;
        else
            rest = shard_suffix(w->filename, f->filename, sbuf, sizeof(sbuf));
        if (!rest)
            continue;
        int n = snprintf(link, sizeof(link), "%s/%s-%.12s%s", store_dir, m->id, w->sha256, rest);
        if (n < 0 || (size_t)n >= sizeof(link) || strcmp(link, wpath) == 0 ||
            (present_path(store_dir, m, f, fpath, sizeof(fpath)) != 0 &&
             pn_model_store_stored_path(store_dir, m, f, fpath, sizeof(fpath)) != 0)) {
            snprintf(err, errlen, "cannot name the companion of %s", f->filename);
            return -1;
        }
        const char *base = strrchr(fpath, '/');
        if (link_atomically(base ? base + 1 : fpath, link) != 0) {
            snprintf(err, errlen, "cannot link %s in the store", f->filename);
            return -1;
        }
    }
    return 0;
}

int pn_model_store_find_sha256(const char *store_dir, const pn_catalog_manifest *catalog,
                               const char *sha256, char *out, size_t cap)
{
    for (int i = 0; catalog && sha256 && i < catalog->n_models; i++) {
        const pn_cat_model *m = &catalog->models[i];
        for (int j = 0; j < m->n_files; j++) {
            const pn_cat_file *f = &m->files[j];
            if (strcmp(f->sha256, sha256) == 0 &&
                pn_model_store_path(store_dir, m, f, out, cap) == 0 &&
                pn_model_store_file_size(out) == f->size)
                return 0;
        }
    }
    if (cap)
        out[0] = '\0';
    return -1;
}
