/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_kv_lazy.c
 * @brief The dense KV ring as zero-on-demand pages, and zeroing a ring.
 * @status complete
 * @issues None
 * @todo None
 *
 * pn_llama_kv_cache_new allocates the ring eagerly (tm_zeros: malloc + memset), so every page
 * is resident from the start and pn_state_reset memsets all of it again. For a state whose
 * attention runs on a die the device holds the live KV; the host ring is written only when the
 * device hands the KV back (another state binds the die, or the host arm takes over). Here the
 * ring is one anonymous private mapping: unwritten pages read as zero and cost no host RAM, and
 * zeroing gives the written pages back at the same addresses instead of touching every page.
 */
#include "llama.h"

#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

static void *map_zero(void *at, size_t bytes)
{
    int fixed = at ? MAP_FIXED : 0;
    void *p = mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | fixed, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

pn_llama_kv_cache *pn_llama_kv_cache_new_lazy(int n_layers, int n_kv_head, int max_seq, int head_dim)
{
    if (n_layers <= 0 || n_kv_head <= 0 || max_seq <= 0 || head_dim <= 0)
        return NULL;
    pn_llama_kv_cache *cache = calloc(1, sizeof(pn_llama_kv_cache));
    if (!cache)
        return NULL;
    cache->n_layers = n_layers;
    cache->max_seq = max_seq;
    cache->k_cache = calloc((size_t)n_layers, sizeof(tm_tensor *));
    cache->v_cache = calloc((size_t)n_layers, sizeof(tm_tensor *));
    size_t per = (size_t)n_kv_head * (size_t)max_seq * (size_t)head_dim * sizeof(float);
    cache->lazy_bytes = 2 * (size_t)n_layers * per;
    cache->lazy_map = cache->k_cache && cache->v_cache ? map_zero(NULL, cache->lazy_bytes) : NULL;
    if (!cache->lazy_map) {
        pn_llama_kv_cache_free(cache);
        return NULL;
    }
    int64_t shape[] = { n_kv_head, max_seq, head_dim };
    char *base = cache->lazy_map;
    for (int i = 0; i < n_layers; i++) {
        cache->k_cache[i] = tm_from_data(base + (2 * (size_t)i) * per, shape, 3, TM_F32);
        cache->v_cache[i] = tm_from_data(base + (2 * (size_t)i + 1) * per, shape, 3, TM_F32);
        if (!cache->k_cache[i] || !cache->v_cache[i]) {
            pn_llama_kv_cache_free(cache);
            return NULL;
        }
    }
    return cache;
}

/* Give a lazy ring's written pages back; they read as zero afterwards. Linux: MADV_DONTNEED on a
 * private anonymous mapping zero-fills and never unmaps. Elsewhere (macOS: DONTNEED keeps the
 * contents) a fixed remap over the same range. 0, or -1 with the mapping intact. */
static int drop_pages(pn_llama_kv_cache *cache)
{
#ifdef __linux__
    return madvise(cache->lazy_map, cache->lazy_bytes, MADV_DONTNEED);
#else
    return map_zero(cache->lazy_map, cache->lazy_bytes) == cache->lazy_map ? 0 : -1;
#endif
}

int pn_llama_kv_cache_zero(pn_llama_kv_cache *cache)
{
    if (!cache)
        return 0;
    if (cache->lazy_map && drop_pages(cache) == 0)
        return 0;
    for (int i = 0; i < cache->n_layers; i++) {
        if (cache->k_cache[i])
            tm_zero_(cache->k_cache[i]);
        if (cache->v_cache[i])
            tm_zero_(cache->v_cache[i]);
    }
    return cache->lazy_map ? -1 : 0;
}
