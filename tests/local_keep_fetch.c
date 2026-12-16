/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * local_keep_fetch.c — one files[].ingot.keep install through Local's real downloader, on a real
 * .ingot (the Qwen4 engram), over file:// (no network): the box's in-flight check speed and
 * memory, and the store it leaves. Run on the box (tests/host/qwen4exp_catalog_k80.sh MODE=keep).
 *   local_keep_fetch <work dir> <.ingot> <.ingot bytes> <decoded sha256> <decoded bytes>
 * <work dir>/www holds the HF layout (a link to the .ingot), <work dir>/store the store. Prints
 * "@assay" lines: keep_ok, seconds, MB/s of .ingot read, peak RSS; the stored .ingot's size and
 * whether a decoded copy exists. Exit 0 = installed as the .ingot, no decoded copy.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../src/local/curl_runner.h"
#include "../src/local/downloader.h"
#include "../src/local/model_store.h"

#define REPO "teamide/qwen4-keep-test"
#define REV  "0123456789abcdef0123456789abcdef01234567"

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

int main(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "usage: %s <work dir> <.ingot> <.ingot bytes> <sha256> <bytes>\n", argv[0]);
        return 2;
    }
    const char *work = argv[1], *ingot = argv[2];
    char www[1024], store[1024], link[1400], base[1100], cmd[2200], err[256];
    char kept[1024], decoded[1024];
    const char *name = strrchr(ingot, '/') ? strrchr(ingot, '/') + 1 : ingot;
    static pn_cat_model m;

    snprintf(www, sizeof(www), "%s/www/" REPO "/resolve/" REV, work);
    snprintf(store, sizeof(store), "%s/store", work);
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s' '%s'", www, store);
    if (system(cmd) != 0 || !pn_curl_path())
        return 2;
    snprintf(link, sizeof(link), "%s/%s", www, name);
    unlink(link);
    if (symlink(ingot, link) != 0)
        return 2;
    snprintf(base, sizeof(base), "file://%s/www", work);

    snprintf(m.id, sizeof(m.id), "qwen4-35b-a3b");
    m.n_files = 1;
    pn_cat_file *f = &m.files[0];
    snprintf(f->role, sizeof(f->role), "extra");
    snprintf(f->hf_repo, sizeof(f->hf_repo), REPO);
    snprintf(f->revision, sizeof(f->revision), REV);
    snprintf(f->filename, sizeof(f->filename), "%.*s", (int)(strlen(name) - 6), name);  /* - ".ingot" */
    snprintf(f->sha256, sizeof(f->sha256), "%s", argv[4]);
    f->size = strtoull(argv[5], NULL, 10);
    f->ingot.present = true;
    f->ingot.keep = true;
    snprintf(f->ingot.hf_repo, sizeof(f->ingot.hf_repo), REPO);
    snprintf(f->ingot.revision, sizeof(f->ingot.revision), REV);
    snprintf(f->ingot.filename, sizeof(f->ingot.filename), "%s", name);
    f->ingot.size = strtoull(argv[3], NULL, 10);

    pn_download_cfg cfg = { store, base, PN_CURL_PROTOCOLS_ANY, NULL, NULL, NULL };
    double t0 = now_s();
    int rc = pn_download_file(&cfg, &m, f, NULL, NULL, err, sizeof(err));
    double dt = now_s() - t0;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    pn_model_store_stored_path(store, &m, f, kept, sizeof(kept));
    pn_model_store_path(store, &m, f, decoded, sizeof(decoded));
    uint64_t stored = pn_model_store_file_size(kept);
    int has_decoded = access(decoded, F_OK) == 0;
    int ok = rc == 0 && stored == f->ingot.size && !has_decoded && pn_model_store_installed(store, &m);
    if (rc != 0)
        printf("keep fetch failed: %s\n", err);
    printf("@assay result keep_ok=%d stored_bytes=%llu decoded_copy=%d\n", ok,
           (unsigned long long)stored, has_decoded);
    printf("@assay metric step=0 keep_s=%.1f keep_ingot_mbps=%.1f keep_rss_peak_mib=%ld\n", dt,
           (double)f->ingot.size / 1e6 / (dt > 0 ? dt : 1), ru.ru_maxrss / 1024);
    return ok ? 0 : 1;
}
