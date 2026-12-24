/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3asr_convert.c
 * @brief  The Qwen3-ASR converter on a tiny synthetic checkpoint (two shards, tied or untied head, a 27-token
 *         vocab): names lose `thinker.`, dims reversed, bytes as stored, head left out only when byte-equal,
 *         token types as llama.cpp's converter assigns them, merges header skipped, hparams and token ids.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "safetensors/safetensors.h"

#include "../src/convert/qwen3asr_convert.h"
#include "../src/formats/gguf.h"

#define DIR "build/test_qwen3asr_convert"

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

static void write_json_files(void)
{
    put("config.json",
        "{\"thinker_config\":{\"audio_start_token_id\":20,\"audio_end_token_id\":21,\"audio_token_id\":22,"
        "\"audio_config\":{\"num_mel_bins\":128,\"d_model\":1024,\"encoder_layers\":24,\"encoder_attention_heads\":16,"
        "\"encoder_ffn_dim\":4096,\"output_dim\":2048,\"downsample_hidden_size\":480,\"n_window\":50,"
        "\"n_window_infer\":800,\"max_source_positions\":1500},"
        "\"text_config\":{\"num_hidden_layers\":28,\"hidden_size\":2048,\"num_attention_heads\":16,"
        "\"num_key_value_heads\":8,\"head_dim\":128,\"intermediate_size\":6144,\"vocab_size\":27,"
        "\"max_position_embeddings\":65536,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,"
        "\"rope_scaling\":{\"mrope_section\":[24,20,20]}}}}");
    put("preprocessor_config.json", "{\"n_fft\":400,\"hop_length\":160,\"feature_size\":128}");
    put("model.safetensors.index.json",
        "{\"weight_map\":{\"thinker.model.norm.weight\":\"s2.safetensors\","
        "\"thinker.model.embed_tokens.weight\":\"s1.safetensors\",\"thinker.lm_head.weight\":\"s2.safetensors\","
        "\"thinker.audio_tower.conv2d1.weight\":\"s1.safetensors\",\"thinker.model.layers.0.self_attn.q_norm.weight\":\"s2.safetensors\"}}");
    put("vocab.json", "{\"a\":0,\"b\":1,\"c\":2,\"d\":3,\"e\":4,\"f\":5,\"g\":6,\"h\":7,\"i\":8,\"j\":9,\"k\":10,"
                      "\"l\":11,\"m\":12,\"n\":13,\"o\":14,\"p\":15,\"q\":16,\"r\":17,\"s\":18,\"t\":19}");
    put("merges.txt", "#version: 0.2\na b\nc d\r\ne f\n");
    put("tokenizer_config.json",
        "{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"added_tokens_decoder\":{"
        "\"20\":{\"content\":\"<|endoftext|>\",\"special\":true},\"21\":{\"content\":\"<|im_start|>\",\"special\":true},"
        "\"22\":{\"content\":\"<|im_end|>\",\"special\":true},\"23\":{\"content\":\"<|fim_prefix|>\",\"special\":false},"
        "\"24\":{\"content\":\"<asr_text>\",\"special\":false}}}");
    put("chat_template.json", "{\"chat_template\":\"T{{x}}\"}");
}

/* Shards: s1 = embed [27,4] + conv [2,1,3,3]; s2 = head [27,4] + norm [4]. `untied` changes one head value. */
static int write_shards(int untied, int f32_norm)
{
    static uint16_t embed[27 * 4], head[27 * 4], conv[18], norm[4];
    for (int i = 0; i < 27 * 4; i++)
        embed[i] = head[i] = (uint16_t)(0x3f80 + i);
    for (int i = 0; i < 18; i++)
        conv[i] = (uint16_t)(0x4000 + i);
    for (int i = 0; i < 4; i++)
        norm[i] = (uint16_t)(0x3f00 + i);
    if (untied)
        head[50] ^= 1;
    int64_t se[2] = { 27, 4 }, sc[4] = { 2, 1, 3, 3 }, sn[1] = { 4 };
    fs_writer *a = fs_writer_new(), *b = fs_writer_new();
    fs_writer_add_tensor(a, "thinker.model.embed_tokens.weight", FS_DTYPE_BF16, se, 2, embed);
    fs_writer_add_tensor(a, "thinker.audio_tower.conv2d1.weight", FS_DTYPE_BF16, sc, 4, conv);
    fs_writer_add_tensor(b, "thinker.lm_head.weight", FS_DTYPE_BF16, se, 2, head);
    fs_writer_add_tensor(b, "thinker.model.layers.0.self_attn.q_norm.weight", FS_DTYPE_BF16, sn, 1, norm);
    static float normf[4] = { 1, 2, 3, 4 };
    if (f32_norm)
        fs_writer_add_tensor(b, "thinker.model.norm.weight", FS_DTYPE_F32, sn, 1, normf);
    else
        fs_writer_add_tensor(b, "thinker.model.norm.weight", FS_DTYPE_BF16, sn, 1, norm);
    int ok = fs_writer_save(a, DIR "/s1.safetensors") && fs_writer_save(b, DIR "/s2.safetensors");
    fs_writer_free(a);
    fs_writer_free(b);
    return ok ? 0 : -1;
}

static int convert(int untied, int keep_head, int f32_norm)
{
    if (write_shards(untied, f32_norm) != 0)
        return -1;
    pn_q3asr_conv_opts o = { .model_dir = DIR, .out = DIR "/out.gguf", .source = "test/repo@abc",
                             .keep_head = keep_head };
    return pn_qwen3asr_convert(&o);
}

/* GGUF array strings are length-prefixed, not NUL-terminated. */
static int arr_str_is(pn_gguf_arr *a, uint64_t idx, const char *want)
{
    const char *p = pn_gguf_arr_str(a, idx);
    uint64_t len = 0;
    if (p)
        memcpy(&len, p - 8, 8);
    return p && len == strlen(want) && memcmp(p, want, len) == 0;
}

static int32_t token_type(pn_gguf_file *g, int id)
{
    pn_gguf_arr *a = pn_gguf_get_arr(g, "tokenizer.ggml.token_type");
    return a && a->elem_type == GGUF_TYPE_INT32 && (uint64_t)id < a->n ? ((int32_t *)a->data)[id] : -1;
}

static void check_tied_output(void)
{
    pn_gguf_file *g = pn_gguf_open(DIR "/out.gguf");
    CHECK(g != NULL);
    if (!g)
        return;
    CHECK(strcmp(pn_gguf_get_str(g, "general.architecture"), "qwen3asr") == 0);
    CHECK(g->n_tensors == 4);
    CHECK(pn_gguf_find_tensor(g, "blk.0.attn_q_norm.weight") != NULL);
    CHECK(pn_gguf_find_tensor(g, "output.weight") == NULL);
    pn_gguf_tensor_info *conv = pn_gguf_find_tensor(g, "audio_tower.conv2d1.weight");
    CHECK(conv && conv->n_dims == 4 && conv->dims[0] == 3 && conv->dims[1] == 3 && conv->dims[2] == 1 &&
          conv->dims[3] == 2 && conv->type == GGUF_QUANT_BF16);
    const uint16_t *cd = pn_gguf_tensor_data(g, "audio_tower.conv2d1.weight");
    CHECK(cd && cd[0] == 0x4000 && cd[17] == 0x4011);
    pn_gguf_tensor_info *emb = pn_gguf_find_tensor(g, "token_embd.weight");
    CHECK(emb && emb->dims[0] == 4 && emb->dims[1] == 27);
    CHECK(pn_gguf_find_kv(g, "qwen3asr.tied_head") && pn_gguf_find_kv(g, "qwen3asr.tied_head")->value.b);
    CHECK(pn_gguf_get_u32(g, "qwen3asr.audio.chunk_frames", 0) == 100);
    CHECK(pn_gguf_get_u32(g, "qwen3asr.attention.head_count_kv", 0) == 8);
    CHECK(pn_gguf_get_u32(g, "qwen3asr.token.asr_text", 0) == 24);
    CHECK(pn_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", 0) == 22);
    CHECK(pn_gguf_get_u32(g, "tokenizer.ggml.padding_token_id", 0) == 20);
    CHECK(pn_gguf_get_arr_n(g, "tokenizer.ggml.tokens") == 27);
    CHECK(pn_gguf_get_arr_n(g, "tokenizer.ggml.merges") == 3);
    pn_gguf_arr *merges = pn_gguf_get_arr(g, "tokenizer.ggml.merges");
    CHECK(merges && arr_str_is(merges, 1, "c d"));
    pn_gguf_arr *toks = pn_gguf_get_arr(g, "tokenizer.ggml.tokens");
    CHECK(toks && arr_str_is(toks, 25, "[PAD25]") && arr_str_is(toks, 3, "d") && arr_str_is(toks, 24, "<asr_text>"));
    CHECK(token_type(g, 3) == 1 && token_type(g, 21) == 3 && token_type(g, 23) == 3 && token_type(g, 24) == 4 &&
          token_type(g, 26) == 5);
    CHECK(strcmp(pn_gguf_get_str(g, "tokenizer.chat_template"), "T{{x}}") == 0);
    CHECK(pn_gguf_get_arr_n(g, "qwen3asr.source.sha256") == 2);
    pn_gguf_close(g);
}

static void check_head_kept(int expect_tied)
{
    pn_gguf_file *g = pn_gguf_open(DIR "/out.gguf");
    CHECK(g != NULL);
    if (!g)
        return;
    CHECK(g->n_tensors == 5);
    const uint16_t *h = pn_gguf_tensor_data(g, "output.weight");
    CHECK(h && h[50] == (uint16_t)((0x3f80 + 50) ^ (expect_tied ? 0 : 1)));
    pn_gguf_kv *kv = pn_gguf_find_kv(g, "qwen3asr.tied_head");
    CHECK(kv && kv->value.b == (expect_tied != 0));
    pn_gguf_close(g);
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    write_json_files();
    CHECK(convert(0, 0, 0) == 0);
    check_tied_output();
    CHECK(convert(1, 0, 0) == 0);
    check_head_kept(0);
    CHECK(convert(0, 1, 0) == 0);
    check_head_kept(1);
    CHECK(convert(0, 0, 1) != 0);
    if (failures) {
        fprintf(stderr, "test_qwen3asr_convert: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3asr_convert: ok\n");
    return 0;
}
