/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* ks_fake_bench — stands in for bench_depth_qwen35 in ks_eval's self-test (test_ks_eval.sh).
 *
 * Prints what the real bench prints: one DEPTHBENCH line per QWEN35_DEPTH_KS pass and a DIGEST
 * line for pass 1. Under FC_PTX_DIR it "loads" every .ptx in that dir the way fc_cuda does and logs
 * its FNV-1a. A fake PTX file steers the result with tokens in its text:
 *   NOLOG      do not log the override (a build that ignores FC_PTX_DIR)
 *   WRONG      change the digest (a kernel that is not bit-exact)
 *   TOKS=<x>   per-user tok/s of every timed pass (default 20.0)
 * Env KS_FAKE_TOKS=<x> and KS_FAKE_WRONG=1 do the same for env-only candidates.
 * Usage: ks_fake_bench <model> <K> <depth> [n_gen] */
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    const char *dir = getenv("FC_PTX_DIR");
    const char *ks = getenv("QWEN35_DEPTH_KS");
    double toks = 20.0;
    uint64_t dg = 0x1234567890abcdefULL;
    (void)argc;
    (void)argv;
    if (getenv("KS_FAKE_TOKS")) toks = atof(getenv("KS_FAKE_TOKS"));
    if (getenv("KS_FAKE_WRONG")) dg ^= 2;
    if (dir) {
        DIR *d = opendir(dir);
        struct dirent *e;
        while (d && (e = readdir(d))) {
            char path[1024];
            if (!strstr(e->d_name, ".ptx")) continue;
            snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
            FILE *f = fopen(path, "rb");
            if (!f) continue;
            static char buf[1 << 20];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            fclose(f);
            buf[n] = 0;
            uint64_t h = 1469598103934665603ULL;
            for (size_t i = 0; i < n; i++)
                h = (h ^ (unsigned char)buf[i]) * 1099511628211ULL;
            if (!strstr(buf, "NOLOG"))
                fprintf(stderr, "[fc_cuda] FC_PTX_DIR: %s %zu bytes fnv1a=%016llx\n", path, n,
                        (unsigned long long)h);
            if (strstr(buf, "WRONG")) dg ^= 1;
            char *t = strstr(buf, "TOKS=");
            if (t) toks = atof(t + 5);
        }
        if (d) closedir(d);
    }
#ifdef KS_FAKE_BENCH2
    fprintf(stderr, "fake bench 2\n");   /* a second, different binary for the KS_BENCH test */
#endif
    int passes = 1;
    for (const char *p = ks; p && *p; p++)
        passes += *p == ',';
    for (int i = 0; i < passes; i++) {
        if (i == 0)
            printf("DIGEST K=1 depth=8192 user=0 steps=128 logits_fnv1a=%016llx\n",
                   (unsigned long long)dg);
        printf("DEPTHBENCH K=1 depth=8192 per_user=%.2f agg=%.2f step_ms=%.1f prefill_s=1.0\n",
               i == 0 ? toks * 0.9 : toks, toks, 1000.0 / toks);
    }
    return 0;
}
