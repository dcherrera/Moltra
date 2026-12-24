/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_hf_bpe_tokenizer.c
 * @brief  hf_bpe_tokenizer on a tiny folder: added_tokens.json ids, an object-form eos_token, the .jinja template
 *         preferred over chat_template.json, vocab_size 0 = largest id + 1, padding up to an explicit size, ids
 *         past vocab_size refused, token types.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../src/convert/hf_bpe_tokenizer.h"
#include "../src/formats/gguf.h"

#define DIR "build/test_hf_bpe"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

static void put(const char *rel, const char *text)
{
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", DIR, rel);
    FILE *f = fopen(path, "w");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

static int32_t type_of(pn_gguf_file *g, int id)
{
    pn_gguf_arr *a = pn_gguf_get_arr(g, "tokenizer.ggml.token_type");
    return a && (uint64_t)id < a->n ? ((int32_t *)a->data)[id] : -1;
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    put("vocab.json", "{\"a\":0,\"b\":1,\"ab\":2}");
    put("merges.txt", "#version: 0.2\na b\n");
    put("added_tokens.json", "{\"<|end|>\":3,\"<|code_0|>\":4,\"<x>\":5}");
    put("tokenizer_config.json", "{\"eos_token\":{\"content\":\"<|end|>\"},\"pad_token\":\"<|end|>\"}");
    put("chat_template.jinja", "J{{m}}");
    put("chat_template.json", "{\"chat_template\":\"wrong\"}");
    char err[256] = "";
    pn_hf_bpe *t = pn_hf_bpe_load(DIR, 0, err, sizeof(err));
    CHECK(t != NULL);
    CHECK(t && pn_hf_bpe_n_tokens(t) == 6);
    CHECK(t && pn_hf_bpe_token_id(t, "<x>") == 5 && pn_hf_bpe_token_id(t, "zz") == -1);
    ft_gguf_kv_buffer kv = { 0 };
    CHECK(t && pn_hf_bpe_write_kv(t, &kv, err, sizeof(err)) == 0);
    pn_hf_bpe_free(t);
    CHECK(ft_gguf_write_file(DIR "/t.gguf", kv.bytes, kv.used, kv.count, NULL, 0, 32) == FT_GGUF_WRITE_OK);
    ft_gguf_kv_free(&kv);
    pn_gguf_file *g = pn_gguf_open(DIR "/t.gguf");
    CHECK(g != NULL);
    if (g) {
        CHECK(pn_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", 99) == 3);
        CHECK(strcmp(pn_gguf_get_str(g, "tokenizer.chat_template"), "J{{m}}") == 0);
        CHECK(type_of(g, 2) == 1 && type_of(g, 3) == 3 && type_of(g, 4) == 3 && type_of(g, 5) == 4);
        CHECK(pn_gguf_get_arr_n(g, "tokenizer.ggml.merges") == 1);
        pn_gguf_close(g);
    }
    t = pn_hf_bpe_load(DIR, 8, err, sizeof(err));
    CHECK(t && pn_hf_bpe_n_tokens(t) == 8 && pn_hf_bpe_token_id(t, "[PAD7]") == 7);
    pn_hf_bpe_free(t);
    CHECK(pn_hf_bpe_load(DIR, 5, err, sizeof(err)) == NULL);
    if (failures) {
        fprintf(stderr, "test_hf_bpe_tokenizer: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_hf_bpe_tokenizer: ok\n");
    return 0;
}
