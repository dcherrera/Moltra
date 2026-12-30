/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_llama_view_lazy.c
 * @brief  A lazy llama view (pn_llama_view_opts.lazy) of the tiny Z-Image text encoder: at build it writes
 *         only the vectors and the embedding table (kept BF16); pn_gguf_acquire writes the picked matrices,
 *         pn_gguf_release gives them back and the next acquire writes them again; once acquired, its hidden
 *         rows (every layer, and an early exit) are byte-equal to the eager Q8_0 view's.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "lib/test.h"

#include "../include/moltra.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf_ingot.h"
#include "../src/models/llama.h"
#include "../src/models/llama_view.h"
#include "zimage_tiny.h"

#define DIR "build/test_llama_view_lazy"
#define ZPATH DIR "/tiny_zimage.gguf"

static tz_model TZ;
static pn_gguf_file *SRC;

static int is_te(const char *name, void *ctx) {
    (void)ctx;
    return strncmp(name, "dit.", 4) != 0 && strncmp(name, "vae.", 4) != 0;
}

static pn_model *view_model(int lazy) {
    const pn_llama_view_opts o = { "zimage.te.", "qwen3", is_te, NULL, PN_LLAMA_VIEW_Q8_0, 64, NULL, NULL, NULL, lazy };
    return pn_llama_view_model(pn_llama_view(SRC, &o), PN_ARCH_QWEN3);
}

static pn_gguf_file *view_of(pn_model *m) { return ((pn_llama_qweights *)m->weights)->gguf; }

/* Tensors a lazy view writes at build: all but the matrices (the embedding table is one, and written). */
static long eager_count(const pn_gguf_file *v, const char *prefix) {
    long n = 0;
    for (uint64_t i = 0; i < v->n_tensors; i++) {
        const pn_gguf_tensor_info *t = &v->tensors[i];
        if ((!prefix || strncmp(t->name.data, prefix, strlen(prefix)) == 0) &&
            (t->n_dims != 2 || strcmp(t->name.data, "token_embd.weight") == 0))
            n++;
    }
    return n;
}

static long count_prefix(const pn_gguf_file *v, const char *prefix) {
    long n = 0;
    for (uint64_t i = 0; i < v->n_tensors; i++)
        n += strncmp(v->tensors[i].name.data, prefix, strlen(prefix)) == 0;
    return n;
}

static bool pick_blk0(const char *name, void *ctx) {
    (void)ctx;
    return strncmp(name, "blk.0.", 6) == 0;
}

static int rows(pn_model *m, int layers, float *out) {
    static const uint32_t ids[5] = { 3, 7, 1, 9, 4 };
    pn_state *st = pn_state_new(m);
    int rc = st ? pn_llama_hidden_rows(m, ids, 5, layers, st, out) : -1;
    pn_state_free(st);
    return rc;
}

static void test_lazy_writes_on_acquire(void) {
    pn_model *e = view_model(0), *z = view_model(1);
    ASSERT_TRUE(e && z);
    if (!e || !z)
        return;
    pn_gguf_file *v = view_of(z);
    ASSERT_INT_EQ(-1, (int)pn_llama_view_written(view_of(e)));
    const long all = (long)v->n_tensors, at_build = eager_count(v, NULL);
    printf("    %ld tensors, %ld written at build\n", all, at_build);
    ASSERT_TRUE(at_build > 0 && at_build < all);
    ASSERT_INT_EQ(at_build, pn_llama_view_written(v));
    const pn_gguf_tensor_info *embd = pn_gguf_find_tensor(v, "token_embd.weight");
    ASSERT_TRUE(embd && embd->type == GGUF_QUANT_BF16);   /* kept as stored */

    ASSERT_INT_EQ(0, pn_gguf_acquire(v, pick_blk0, NULL, 0));
    const long blk0 = count_prefix(v, "blk.0."), blk0_eager = eager_count(v, "blk.0.");
    ASSERT_INT_EQ(at_build + blk0 - blk0_eager, pn_llama_view_written(v));
    ASSERT_INT_EQ(0, pn_gguf_acquire(v, NULL, NULL, 0));
    ASSERT_INT_EQ(all, pn_llama_view_written(v));

    enum { N = 5 * TZ_CAP };
    float a[N], b[N], a1[N], b1[N];
    ASSERT_INT_EQ(0, rows(e, 0, a));
    ASSERT_INT_EQ(0, rows(z, 0, b));
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
    ASSERT_INT_EQ(0, rows(e, 1, a1));
    ASSERT_INT_EQ(0, rows(z, 1, b1));
    ASSERT_TRUE(memcmp(a1, b1, sizeof(a1)) == 0);
    ASSERT_TRUE(memcmp(a, a1, sizeof(a)) != 0);   /* the exit layer matters */

    /* released: unwritten (its pages dropped), the next acquire writes it again, same rows */
    pn_gguf_release(v, pick_blk0, NULL);
    ASSERT_INT_EQ(all - blk0, pn_llama_view_written(v));
    ASSERT_INT_EQ(0, pn_gguf_acquire(v, pick_blk0, NULL, 0));
    ASSERT_INT_EQ(all, pn_llama_view_written(v));
    ASSERT_INT_EQ(0, rows(z, 0, b));
    ASSERT_TRUE(memcmp(a, b, sizeof(a)) == 0);
    pn_model_free(e);
    pn_model_free(z);
}

int main(void) {
    printf("lazy llama view (tiny Z-Image text encoder)\n");
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    (void)tz_get, (void)tz_write_qwen3;
    tz_build(&TZ);
    if (tz_write(&TZ, ZPATH, NULL) != 0 || !(SRC = pn_gguf_open(ZPATH))) {
        printf("cannot write the tiny model\n");
        return 1;
    }
    RUN_TEST(lazy_writes_on_acquire);
    pn_gguf_close(SRC);
    tz_free(&TZ);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
