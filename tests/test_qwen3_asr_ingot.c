/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3_asr_ingot.c
 * @brief  A Qwen3-ASR model kept as .ingot loads like its plain GGUF: the tiny model
 *         (qwen3_asr_tiny.c) in both forms transcribes the same audio to the same text.
 * @status Done.
 * @issues None
 * @todo   None
 *
 * CPU build: the coded load decodes every tensor (no probe faults). CUDA build (one die): the
 * decoder and the encoder are both on the die, and after the coded load the decoded bytes of
 * every decoder layer, the head, the embedding and the tower are given back (reads fault), while
 * the plain file's same bytes read fine (the probe can tell). Faults are caught in process
 * (sigsetjmp): no child processes.
 *
 * Red proof (CUDA build flags): -DPN_LLAMA_CUDA_RED=3 keeps the decoder layers decoded (the
 * fault check fails); -DPN_LLAMA_CUDA_RED=4 drops the coded file's pages after the decoder
 * upload, as the plain mmap is dropped (the tower is zeroed: the transcripts differ).
 */
#include <math.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/models/llama.h"
#include "../src/models/qwen3_asr_load.h"
#include "ingot/container/ingot_writer.h"
#include "qwen3_asr_tiny.h"

#define DIR "build/test_qwen3_asr_ingot"
#define SR 16000
#define AUDIO_S 2.5
#define MAX_TOKENS 24

static int g_failed;

static void check(int ok, const char *what)
{
    printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    g_failed |= !ok;
}

static sigjmp_buf g_jb;
static void on_fault(int sig) { siglongjmp(g_jb, sig); }

/* Whether reading *p faults (caught here; no child process). */
static int reads_fault(const volatile uint8_t *p)
{
    struct sigaction sa, old_segv, old_bus;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_fault;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &old_segv);
    sigaction(SIGBUS, &sa, &old_bus);
    volatile int faulted = 0;
    if (sigsetjmp(g_jb, 1) == 0) {
        volatile uint8_t x = *p;
        (void)x;
    } else {
        faulted = 1;
    }
    sigaction(SIGSEGV, &old_segv, NULL);
    sigaction(SIGBUS, &old_bus, NULL);
    return faulted;
}

static const char *const PROBES[] = {
    "blk.0.attn_q.weight", "blk.1.ffn_down.weight", "output.weight", "token_embd.weight",
    "audio_tower.layers.0.fc1.weight", "audio_tower.layers.1.self_attn.q_proj.weight",
    "audio_tower.conv_out.weight",
};
#define N_PROBES (int)(sizeof PROBES / sizeof PROBES[0])

typedef struct {
    char text[2048];
    int n_tokens;
    int on_die;   /* decoder uploaded and the encoder's table is the die's */
    int faults;   /* probes whose middle byte faults */
} outcome;

static int run(const char *path, const float *pcm, size_t n, outcome *o)
{
    memset(o, 0, sizeof *o);
    pn_model *m = pn_load(path);
    if (!m)
        return -1;
    const pn_qwen3_asr_model *asr = m->asr;
#ifdef USE_CUDA
    o->on_die = pn_llama_model_gpu_loaded(m) && asr && asr->ops;
#else
    (void)asr;
#endif
    pn_gguf_file *g = ((const pn_llama_qweights *)m->weights)->gguf;
    for (int i = 0; i < N_PROBES; i++) {
        const pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, PROBES[i]);
        size_t numel = t ? (size_t)t->dims[0] * (t->n_dims > 1 ? (size_t)t->dims[1] : 1) : 0;
        size_t bytes = t ? pn_gguf_type_size(t->type, numel) : 0;
        if (t && reads_fault((const uint8_t *)g->data + t->offset + bytes / 2))
            o->faults++;
    }
    pn_state *st = pn_state_new(m);
    pn_asr_opts opts = { NULL, NULL, MAX_TOKENS, 1 };
    pn_asr_result r;
    int rc = st ? pn_asr_transcribe(m, st, pcm, n, SR, &opts, NULL, NULL, &r) : -1;
    if (rc == 0) {
        snprintf(o->text, sizeof o->text, "%s", r.text ? r.text : "");
        o->n_tokens = r.n_tokens;
        pn_asr_result_free(&r);
    }
    pn_state_free(st);
    pn_model_free(m);
    return rc;
}

int main(void)
{
    char gguf[256], ingot[256];
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    snprintf(gguf, sizeof gguf, "%s/tiny-qwen3asr.gguf", DIR);
    snprintf(ingot, sizeof ingot, "%s/tiny-qwen3asr.ingot", DIR);
    ingot_encode_options eo = { .threads = 2 };
    ingot_encode_stats es;
    if (qwen3_asr_tiny_write(gguf) != 0 || ingot_encode_file(gguf, ingot, &eo, &es) != 0) {
        printf("FAIL: could not write the tiny model\n");
        return 1;
    }
    size_t n = (size_t)(AUDIO_S * SR);
    float *pcm = malloc(n * sizeof(float));
    for (size_t i = 0; pcm && i < n; i++)
        pcm[i] = 0.3f * sinf(2.0f * 3.14159265f * 220.0f * (float)i / SR) +
                 0.1f * sinf(2.0f * 3.14159265f * 1250.0f * (float)i / SR) * (float)(i % 4000) / 4000.0f;
    outcome plain, coded;
    printf("test_qwen3_asr_ingot\n");
    void *none = mmap(NULL, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    check(none != MAP_FAILED && reads_fault(none), "the probe catches a fault");
    if (none != MAP_FAILED)
        munmap(none, 4096);
    check(pcm && run(gguf, pcm, n, &plain) == 0, "plain GGUF loads and transcribes");
    check(run(ingot, pcm, n, &coded) == 0, ".ingot loads and transcribes");
    printf("  plain: %d tokens \"%.60s\"\n  coded: %d tokens \"%.60s\"\n", plain.n_tokens, plain.text,
           coded.n_tokens, coded.text);
    check(plain.n_tokens > 0 && plain.n_tokens == coded.n_tokens && strcmp(plain.text, coded.text) == 0,
          "the same transcript from both files");
    printf("  faulting probes: plain %d, coded %d of %d\n", plain.faults, coded.faults, N_PROBES);
    check(plain.faults == 0, "the plain file's bytes read (the probe can tell)");
#ifdef USE_CUDA
    check(plain.on_die && coded.on_die, "decoder and encoder on the die, both files");
    check(coded.faults == N_PROBES, "the coded file gave back every layer, the head, the embedding, the tower");
#else
    check(coded.faults == 0, "the coded file decoded every tensor (the CPU computes from them)");
#endif
    free(pcm);
    printf(g_failed ? "test_qwen3_asr_ingot: FAILED\n" : "test_qwen3_asr_ingot: all passed\n");
    return g_failed;
}
