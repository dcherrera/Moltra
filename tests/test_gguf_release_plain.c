/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * pn_gguf_release on a plain GGUF (the tiny Qwen4 trunk and its engram shard): a released tensor's
 * resident file pages leave the process (Linux smaps; elsewhere that part skips), and its bytes
 * read back the same afterwards, in both files. Red: -DPN_GGUF_PLAIN_RED=1 keeps the pages, and
 * the drop test fails.
 */
#include "lib/test.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/formats/gguf_ingot.h"
#include "qwen4exp_tiny.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DIR "build/test_qwen4exp/gguf_release_plain"

static tiny_paths g_p;

static size_t tensor_size(const pn_gguf_tensor_info *t) {
    uint64_t numel = 1;
    for (uint32_t d = 0; d < t->n_dims && d < 4; d++)
        numel *= t->dims[d];
    return pn_gguf_type_size(t->type, (size_t)numel);
}

static const pn_gguf_tensor_info *largest(const pn_gguf_file *f) {
    const pn_gguf_tensor_info *best = NULL;
    for (uint64_t i = 0; i < f->n_tensors; i++)
        if (!best || tensor_size(&f->tensors[i]) > tensor_size(best))
            best = &f->tensors[i];
    return best;
}

static bool pick_one(const char *name, void *ctx) { return strcmp(name, (const char *)ctx) == 0; }

/* Rss (kB) of this process's mapping that holds p (/proc/self/smaps), or -1 without smaps (not Linux). */
static long mapping_rss_kb(const void *p) {
    FILE *f = fopen("/proc/self/smaps", "r");
    char line[512];
    int in = 0;
    long rss = -1;
    while (f && rss < 0 && fgets(line, sizeof line, f)) {
        unsigned long lo, hi;
        if (sscanf(line, "%lx-%lx ", &lo, &hi) == 2 && strchr(line, '-') < strchr(line, ' '))
            in = (uintptr_t)p >= lo && (uintptr_t)p < hi;
        else if (in && strncmp(line, "Rss:", 4) == 0)
            rss = atol(line + 4);
    }
    if (f)
        fclose(f);
    return rss;
}

/* The largest tensor of path, read whole (resident), released alone: the mapping's resident kB fall by at
 * least 3/4 of its interior pages (Linux), and its bytes read back the same. */
static void release_largest(const char *path) {
    pn_gguf_file *g = pn_gguf_open(path);
    ASSERT_NOT_NULL(g);
    if (!g)
        return;
    const pn_gguf_tensor_info *t = largest(g);
    const size_t page = (size_t)sysconf(_SC_PAGESIZE), n = tensor_size(t);
    const uint8_t *p = (const uint8_t *)g->data + t->offset;
    const uintptr_t lo = ((uintptr_t)p + page - 1) / page * page, hi = ((uintptr_t)p + n) / page * page;
    ASSERT_TRUE(hi > lo);   /* a tensor with interior pages to drop */
    uint8_t *copy = malloc(n);
    ASSERT_NOT_NULL(copy);
    if (!copy || hi <= lo) {
        free(copy);
        pn_gguf_close(g);
        return;
    }
    memcpy(copy, p, n);   /* every page of it resident */
    const long held = mapping_rss_kb(p);
    pn_gguf_release(g, pick_one, (void *)t->name.data);
    const long after = mapping_rss_kb(p), interior_kb = (long)((hi - lo) / 1024);
    if (held < 0) {
        printf("    [SKIP] no /proc/self/smaps: the page drop is not measured here\n");
    } else {
        printf("    %s: %s %zu B; mapping resident %ld kB read, %ld kB released (interior %ld kB)\n",
               strrchr(path, '/') ? strrchr(path, '/') + 1 : path, t->name.data, n, held, after, interior_kb);
        ASSERT_TRUE(held - after >= interior_kb * 3 / 4);
    }
    ASSERT_TRUE(memcmp(copy, p, n) == 0);   /* faulted back from the file */
    free(copy);
    pn_gguf_close(g);
}

static void test_trunk_release_drops_pages(void) { release_largest(g_p.trunk); }

static void test_engram_release_drops_pages(void) { release_largest(g_p.engram); }

/* Every tensor released (the loaders' last release): every tensor still reads its bytes. */
static void test_release_all_reads_back(void) {
    pn_gguf_file *g = pn_gguf_open(g_p.trunk), *ref = pn_gguf_open(g_p.trunk);
    ASSERT_NOT_NULL(g);
    ASSERT_NOT_NULL(ref);
    if (!g || !ref) {
        pn_gguf_close(g);
        pn_gguf_close(ref);
        return;
    }
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < g->data_size; i += 64)
        sink ^= ((const uint8_t *)g->data)[i];
    (void)sink;
    pn_gguf_release(g, NULL, NULL);
    ASSERT_INT_EQ((int)ref->data_size, (int)g->data_size);
    ASSERT_TRUE(memcmp(g->data, ref->data, g->data_size) == 0);
    pn_gguf_close(g);
    pn_gguf_close(ref);
}

int main(void) {
    printf("test_gguf_release_plain\n");
    tiny_opts two = { .engram_shard = 1 };
    if (qwen4exp_tiny_write(DIR, "plain", &two, &g_p) != 0) {
        printf("  cannot write the tiny trunk -- FAIL\n");
        return 1;
    }
    RUN_TEST(trunk_release_drops_pages);
    RUN_TEST(engram_release_drops_pages);
    RUN_TEST(release_all_reads_back);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
