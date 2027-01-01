/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_kv_lazy.c
 * @brief  The zero-on-demand KV ring (llama_kv_lazy.c): no page resident until written, zeroing gives
 *         the written pages back and reads zero, an eager ring still zeroes; host admission leaves the
 *         lazy ring out; and the tiny Qwen3-ASR model transcribes the same with a lazy ring as with the
 *         eager one (the CPU path writes and reads the ring), again after the reset, with nothing
 *         resident after pn_state_reset.
 *
 * CUDA build (one die, tests/run_die_tests.sh): the die arm (attention on the die) takes the lazy ring
 * at load by itself and its passes leave it unwritten (the die holds the KV); the host arm
 * (PN_LLAMA_CUDA_HOST_ATTN=1: attention on the host) writes and reads it as the CPU path does.
 * Red proof: -DPN_LLAMA_CUDA_RED=10 keeps a die-resident load's host ring eager (the die arm fails).
 *
 * Residency is read with mincore(2). No child processes.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/core/engine.h"
#include "../src/core/mem/pn_session_host_fit.h"
#include "../src/models/llama.h"
#include "../src/models/qwen3_asr_load.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_llama_kv_lazy"
#define SR 16000
#define AUDIO_S 2.5
#define MAX_TOKENS 24

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

/* Resident pages of a lazy ring's mapping. */
static long resident(const pn_llama_kv_cache *kv)
{
    long page = sysconf(_SC_PAGESIZE);
    size_t pages = (kv->lazy_bytes + (size_t)page - 1) / (size_t)page;
    unsigned char *vec = malloc(pages);
    if (!vec || mincore(kv->lazy_map, kv->lazy_bytes, (void *)vec) != 0) {
        free(vec);
        return -1;
    }
    long n = 0;
    for (size_t i = 0; i < pages; i++)
        n += vec[i] & 1;
    free(vec);
    return n;
}

static float *at(tm_tensor *t, int head, int pos, int max_seq, int dim, int hd)
{
    return (float *)t->data + ((size_t)head * max_seq + pos) * hd + dim;
}

static void test_ring(void)
{
    enum { L = 2, KVH = 2, SEQ = 4096, HD = 64 };
    pn_llama_kv_cache *kv = pn_llama_kv_cache_new_lazy(L, KVH, SEQ, HD);
    check(kv && kv->lazy_map && kv->lazy_bytes == (size_t)2 * L * KVH * SEQ * HD * sizeof(float),
          "a lazy ring maps every layer's K and V");
    if (!kv)
        return;
    check(resident(kv) == 0, "no page resident before a write");
    *at(kv->v_cache[1], 1, 100, SEQ, 3, HD) = 2.5f;
    *at(kv->k_cache[0], 0, 0, SEQ, 0, HD) = -1.0f;
    long r = resident(kv);
    check(r >= 1 && r <= 2, "a write makes only its page resident");
    check(*at(kv->v_cache[1], 1, 100, SEQ, 3, HD) == 2.5f && *at(kv->v_cache[0], 1, 100, SEQ, 3, HD) == 0.0f &&
              *at(kv->k_cache[1], 1, 100, SEQ, 3, HD) == 0.0f,
          "layers and K / V are separate slices");
    check(pn_llama_kv_cache_zero(kv) == 0 && resident(kv) == 0, "zeroing gives the written pages back");
    check(*at(kv->v_cache[1], 1, 100, SEQ, 3, HD) == 0.0f && *at(kv->k_cache[0], 0, 0, SEQ, 0, HD) == 0.0f,
          "and the ring reads zero");
    pn_llama_kv_cache_free(kv);

    pn_llama_kv_cache *eager = pn_llama_kv_cache_new(L, KVH, 64, HD);
    if (eager)
        *at(eager->k_cache[1], 1, 7, 64, 5, HD) = 4.0f;
    check(eager && !eager->lazy_map && pn_llama_kv_cache_zero(eager) == 0 &&
              *at(eager->k_cache[1], 1, 7, 64, 5, HD) == 0.0f,
          "an eager ring is still zeroed");
    pn_llama_kv_cache_free(eager);
}

static int transcribe(pn_model *m, pn_state *st, const float *pcm, size_t n, char *text, size_t cap)
{
    pn_asr_opts opts = { NULL, NULL, MAX_TOKENS, 1 };
    pn_asr_result r;
    if (pn_asr_transcribe(m, st, pcm, n, SR, &opts, NULL, NULL, &r) != 0)
        return -1;
    snprintf(text, cap, "%s", r.text ? r.text : "");
    int t = r.n_tokens;
    pn_asr_result_free(&r);
    return t;
}

/* die: attention on the die (a CUDA build's default load), else on the host (the CPU, or the die's
 * PN_LLAMA_CUDA_HOST_ATTN=1 arm). */
static void test_asr(const float *pcm, size_t n, int die)
{
    char path[256];
    snprintf(path, sizeof path, "%s/tiny-qwen3asr.gguf", DIR);
    pn_model *m = qwen3_asr_tiny_write(path) == 0 ? pn_load(path) : NULL;
    check(m != NULL, "the tiny Qwen3-ASR model loads");
    if (!m)
        return;
#ifdef USE_CUDA
    check(pn_llama_cuda_attention_on_die(m) == die, die ? "attention on the die" : "attention on the host");
#endif
    check(m->config.host_kv_lazy == die, die ? "the die-resident load takes a lazy ring by itself"
                                             : "a host-attention load keeps the eager ring");
    m->config.host_kv_lazy = 0;   /* the eager reference */
    uint64_t eager_bytes = pn_session_host_bytes(&m->config);
    pn_state *st = pn_state_new(m);
    char want[2048] = "", got[2048] = "", again[2048] = "";
    int wn = st ? transcribe(m, st, pcm, n, want, sizeof want) : -1;
    check(st && !((pn_llama_kv_cache *)st->kv_cache)->lazy_map && wn > 0, "an eager ring transcribes");
    pn_state_free(st);

    m->config.host_kv_lazy = 1;   /* what a die-resident load sets; the CPU path writes the ring */
    uint64_t ring = 2ull * m->config.n_layer * m->config.n_kv_head * (uint64_t)pn_dense_session_max_seq(&m->config) *
                    (uint64_t)pn_head_dim(&m->config) * sizeof(float);
    check(eager_bytes - pn_session_host_bytes(&m->config) == ring, "host admission leaves the lazy ring out");
    st = pn_state_new(m);
    pn_llama_kv_cache *kv = st ? st->kv_cache : NULL;
    check(kv && kv->lazy_map, "the state takes a lazy ring");
    if (!kv) {
        pn_model_free(m);
        return;
    }
    int gn = transcribe(m, st, pcm, n, got, sizeof got);
    long used = resident(kv);
    int an = transcribe(m, st, pcm, n, again, sizeof again);
    printf("  eager %d tokens \"%.50s\"\n  lazy  %d tokens \"%.50s\"\n", wn, want, gn, got);
    check(gn == wn && strcmp(got, want) == 0, "the same transcript with a lazy ring");
    check(an == wn && strcmp(again, want) == 0, "and again after the reset inside the next pass");
    if (die)
        check(used == 0, "the die holds the KV: the passes leave the host ring unwritten");
    else
        check(used > 0, "the host path wrote the ring (the comparison reads it)");
    pn_state_reset(st);
    check(resident(kv) == 0, "nothing resident after pn_state_reset");
    pn_state_free(st);
    pn_model_free(m);
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    printf("test_llama_kv_lazy\n");
    test_ring();
    size_t n = (size_t)(AUDIO_S * SR);
    float *pcm = malloc(n * sizeof(float));
    for (size_t i = 0; pcm && i < n; i++)
        pcm[i] = 0.3f * sinf(2.0f * 3.14159265f * 220.0f * (float)i / SR) +
                 0.1f * sinf(2.0f * 3.14159265f * 1250.0f * (float)i / SR) * (float)(i % 4000) / 4000.0f;
#ifdef USE_CUDA
    if (pcm) {
        printf(" die arm\n");
        test_asr(pcm, n, 1);
        printf(" host-attention arm\n");
        setenv("PN_LLAMA_CUDA_HOST_ATTN", "1", 1);
        test_asr(pcm, n, 0);
        unsetenv("PN_LLAMA_CUDA_HOST_ATTN");
    }
#else
    if (pcm)
        test_asr(pcm, n, 0);
#endif
    free(pcm);
    printf(g_failed ? "test_llama_kv_lazy: FAILED\n" : "test_llama_kv_lazy: all passed\n");
    return g_failed;
}
