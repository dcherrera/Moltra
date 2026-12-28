/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_lib_embed.c
 * @brief  libmoltra.a embedded in a program: two copies of a tiny dense model loaded at once, both generate,
 *         both free (the shared CPU pool outlives the first free); a load cancelled before it starts and one
 *         cancelled from its own progress callback return NULL; a missing path and a garbage file return an
 *         error instead of exiting; nothing reaches stdout; log lines reach the pn_set_log_fn sink.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../include/moltra.h"
#include "../src/core/engine_pool.h"
#include "../src/formats/gguf_kv_write.h"
#include "tt/convert/ft_gguf_write.h"

#define DIR "build/test_lib_embed"
#define D 32
#define FF 64
#define V 8
#define L 2

static int failures;
static int log_lines;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

static void on_log(const char *line, void *user)
{
    (void)line;
    (void)user;
    log_lines++;
}

static float *noise(size_t n, unsigned seed, float scale)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; v && i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        v[i] = scale * ((float)((seed >> 8) & 0xffff) / 32768.0f - 1.0f);
    }
    return v;
}

static float *ones(size_t n)
{
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; v && i < n; i++)
        v[i] = 1.0f;
    return v;
}

/* A two-layer llama-style model, F32 weights, an 8-token byte vocab. */
static int write_tiny(const char *path)
{
    static const char *const tok[V] = { "a", "b", "c", "d", " ", "<|endoftext|>", "x", "y" };
    int32_t type[V] = { 1, 1, 1, 1, 1, 3, 1, 1 };
    ft_gguf_kv_buffer kv = { 0 };
    ft_gguf_kv_add_string(&kv, "general.architecture", "llama");
    ft_gguf_kv_add_u32(&kv, "llama.vocab_size", V);
    ft_gguf_kv_add_u32(&kv, "llama.embedding_length", D);
    ft_gguf_kv_add_u32(&kv, "llama.attention.head_count", 4);
    ft_gguf_kv_add_u32(&kv, "llama.attention.head_count_kv", 4);
    ft_gguf_kv_add_u32(&kv, "llama.block_count", L);
    ft_gguf_kv_add_u32(&kv, "llama.feed_forward_length", FF);
    ft_gguf_kv_add_u32(&kv, "llama.context_length", 64);
    ft_gguf_kv_add_f32(&kv, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    ft_gguf_kv_add_string(&kv, "tokenizer.ggml.model", "gpt2");
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.tokens", tok, V);
    pn_gguf_kv_add_arr(&kv, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, type, V);
    pn_gguf_kv_add_arr_str(&kv, "tokenizer.ggml.merges", tok, 0);
    ft_gguf_kv_add_u32(&kv, "tokenizer.ggml.eos_token_id", 5);
    ft_gguf_write_tensor t[3 + 9 * L];
    float *bufs[3 + 9 * L];
    char names[9 * L][48];
    int n = 0;
#define TENSOR(nm, a, b, data)                                                                                   \
    do {                                                                                                         \
        bufs[n] = (data);                                                                                        \
        t[n] = (ft_gguf_write_tensor){ (nm), (b) > 1 ? 2u : 1u, { (a), (b), 1, 1 }, 0u /* F32 */, bufs[n],     \
                                       (uint64_t)(a) * (b) * 4 };                                                  \
        n++;                                                                                                     \
    } while (0)
    TENSOR("token_embd.weight", D, V, noise((size_t)D * V, 1, 0.5f));
    TENSOR("output_norm.weight", D, 1, ones(D));
    TENSOR("output.weight", D, V, noise((size_t)D * V, 2, 0.5f));
    static const char *const per[9] = { "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                                        "ffn_norm", "ffn_gate", "ffn_up", "ffn_down" };
    for (int l = 0; l < L; l++) {
        for (int k = 0; k < 9; k++) {
            char *nm = names[l * 9 + k];
            snprintf(nm, 48, "blk.%d.%s.weight", l, per[k]);
            uint64_t a = k == 8 ? FF : D, b = k == 0 || k == 5 ? 1 : k >= 6 && k <= 7 ? FF : D;
            TENSOR(nm, a, b, k == 0 || k == 5 ? ones(D) : noise((size_t)(a * b), (unsigned)(10 + l * 9 + k), 0.2f));
        }
    }
    int rc = ft_gguf_write_file(path, kv.bytes, kv.used, kv.count, t, (uint32_t)n, 32);
    for (int i = 0; i < n; i++)
        free(bufs[i]);
    ft_gguf_kv_free(&kv);
    return rc == FT_GGUF_WRITE_OK ? 0 : -1;
}

typedef struct {
    volatile int cancel;
    int calls;
    double last;
} progress_seen;

static void on_progress(double fraction, const char *stage, void *user)
{
    progress_seen *p = user;
    (void)stage;
    p->calls++;
    p->last = fraction;
}

static void cancel_at_first_layer(double fraction, const char *stage, void *user)
{
    progress_seen *p = user;
    p->calls++;
    if (strcmp(stage, "layers") == 0)
        p->cancel = 1;
    (void)fraction;
}

static void test_two_models(const char *path)
{
    char err[256];
    progress_seen seen = { 0, 0, 0 };
    pn_open_opts o = { "cpu", 2, on_progress, &seen, &seen.cancel, 0 };
    pn_model *a = pn_open(path, &o, err, sizeof(err)), *b = pn_open(path, &o, err, sizeof(err));
    CHECK(a && b);
    CHECK(seen.calls >= 4 && seen.last == 1.0);
    if (!a || !b)
        return;
    int threaded = pn_engine_pool_users() > 0;   /* USE_THREADS builds share one pool */
    CHECK(!threaded || pn_engine_pool_users() == 2);
    CHECK(pn_model_caps(a) == PN_CAP_CHAT);
    pn_model_status st;
    CHECK(pn_model_status_get(a, &st) == 0 && strcmp(st.arch, "llama") == 0 && strcmp(st.profile, "cpu") == 0 &&
          strcmp(st.backend, "cpu") == 0 && st.weights_bytes > 0);
    pn_sampling_params sp = pn_sampling_defaults();
    sp.temperature = 0.0f;
    pn_state *sa = pn_state_new(a);
    char *ta = sa ? pn_generate(a, sa, "abc", 4, &sp) : NULL;
    pn_state_free(sa);
    pn_model_free(a);   /* b keeps the shared pool */
    CHECK(!threaded || pn_engine_pool_users() == 1);
    pn_state *sb = pn_state_new(b);
    char *tb = sb ? pn_generate(b, sb, "abc", 4, &sp) : NULL;
    CHECK(ta && tb && strcmp(ta, tb) == 0);
    free(ta);
    free(tb);
    pn_state_free(sb);
    pn_model_free(b);
    CHECK(pn_engine_pool_users() == 0);
}

static void test_cancel_and_errors(const char *path)
{
    char err[256];
    progress_seen pre = { 1, 0, 0 }, mid = { 0, 0, 0 };
    pn_open_opts o = { "cpu", 0, on_progress, &pre, &pre.cancel, 0 };
    CHECK(pn_open(path, &o, err, sizeof(err)) == NULL && strstr(err, "cancel") != NULL && pre.calls == 0);
    pn_open_opts m = { "cpu", 0, cancel_at_first_layer, &mid, &mid.cancel, 0 };
    CHECK(pn_open(path, &m, err, sizeof(err)) == NULL && strstr(err, "cancel") != NULL && mid.calls > 0);
    CHECK(pn_open(DIR "/missing.gguf", NULL, err, sizeof(err)) == NULL && strstr(err, "missing.gguf") != NULL);
    pn_open_opts q = { "mac-q8", 0, NULL, NULL, NULL, 0 };   /* not offered: refused, never loaded as bf16 */
    CHECK(pn_open(path, &q, err, sizeof(err)) == NULL && strstr(err, "mac-q8") != NULL);
    FILE *f = fopen(DIR "/garbage.gguf", "wb");
    if (f) {
        fputs("GGUF but not really a model file at all", f);
        fclose(f);
    }
    CHECK(pn_open(DIR "/garbage.gguf", NULL, err, sizeof(err)) == NULL && err[0] != 0);
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    if (write_tiny(DIR "/tiny.gguf") != 0) {
        fprintf(stderr, "test_lib_embed: cannot write the tiny model\n");
        return 1;
    }
    /* stdout and stderr go to files for the whole test: the library writes nothing to either (logs go to the
     * sink); CHECK failures are counted and reported after stderr comes back */
    fflush(stdout);
    fflush(stderr);
    int saved = dup(1), saved_err = dup(2), fd = open(DIR "/stdout.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int fd_err = open(DIR "/stderr.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    dup2(fd, 1);
    dup2(fd_err, 2);
    close(fd);
    close(fd_err);
    pn_set_log_fn(on_log, NULL);
    test_two_models(DIR "/tiny.gguf");
    test_cancel_and_errors(DIR "/tiny.gguf");
    pn_set_log_fn(NULL, NULL);
    fflush(stdout);
    fflush(stderr);
    dup2(saved, 1);
    dup2(saved_err, 2);
    close(saved);
    close(saved_err);
    struct stat st;
    CHECK(stat(DIR "/stdout.txt", &st) == 0 && st.st_size == 0);
    struct stat se;
    int quiet = stat(DIR "/stderr.txt", &se) == 0 && se.st_size == 0;
    if (!quiet)
        fprintf(stderr, "test_lib_embed: the library wrote to stderr (" DIR "/stderr.txt), not the log sink\n");
    failures += !quiet;
    CHECK(log_lines > 0);
    if (failures) {
        fprintf(stderr, "test_lib_embed: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_lib_embed: ok\n");
    return 0;
}
