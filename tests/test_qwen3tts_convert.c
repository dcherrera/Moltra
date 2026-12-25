/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3tts_convert.c
 * @brief  The Qwen3-TTS converter on a tiny synthetic checkpoint written under build/: talker layers under
 *         llama.cpp names, other model tensors as stored (BF16), codec tensors prefixed (F32), dims in GGUF order,
 *         bytes unchanged, the hyper-parameter / id / sampling / tokenizer / provenance keys; a non-F32 codec tensor
 *         and a missing codec file are refused.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "safetensors/safetensors.h"

#include "../src/convert/qwen3tts_convert.h"
#include "../src/formats/gguf.h"

#define DIR "build/test_qwen3tts_convert"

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
        "{\"tts_bos_token_id\":30,\"tts_eos_token_id\":31,\"tts_pad_token_id\":32,"
        "\"speaker_encoder_config\":{\"enc_dim\":2048,\"sample_rate\":24000},"
        "\"talker_config\":{\"num_hidden_layers\":28,\"hidden_size\":2048,\"num_attention_heads\":16,"
        "\"num_key_value_heads\":8,\"head_dim\":128,\"intermediate_size\":6144,\"vocab_size\":3072,"
        "\"max_position_embeddings\":32768,\"num_code_groups\":16,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,"
        "\"codec_pad_id\":2148,\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
        "\"codec_nothink_id\":2155,\"codec_think_bos_id\":2156,\"codec_think_eos_id\":2157,"
        "\"text_vocab_size\":24,\"text_hidden_size\":2048,"
        "\"codec_language_id\":{\"chinese\":2055,\"english\":2050},"
        "\"code_predictor_config\":{\"num_hidden_layers\":5,\"hidden_size\":1024,\"num_attention_heads\":16,"
        "\"num_key_value_heads\":8,\"head_dim\":128,\"intermediate_size\":3072,\"vocab_size\":2048,"
        "\"max_position_embeddings\":65536,\"num_code_groups\":16,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000}}}");
    put("generation_config.json", "{\"do_sample\":true,\"repetition_penalty\":1.05,\"temperature\":0.9,\"top_p\":1.0,"
                                  "\"top_k\":50,\"subtalker_temperature\":0.8,\"subtalker_top_k\":40,"
                                  "\"subtalker_top_p\":1.0,\"max_new_tokens\":8192}");
    put("speech_tokenizer/config.json",
        "{\"model_type\":\"qwen3_tts_tokenizer_12hz\",\"output_sample_rate\":24000,\"decoder_config\":{"
        "\"codebook_size\":2048,\"codebook_dim\":512,\"latent_dim\":1024,\"hidden_size\":512,"
        "\"num_attention_heads\":16,\"head_dim\":64,\"num_hidden_layers\":8,\"intermediate_size\":1024,"
        "\"sliding_window\":72,\"decoder_dim\":1536,\"num_quantizers\":16,\"rope_theta\":10000,"
        "\"rms_norm_eps\":1e-05,\"upsample_rates\":[8,5,4,3],\"upsampling_ratios\":[2,2]}}");
    put("vocab.json", "{\"a\":0,\"b\":1,\"c\":2,\"d\":3,\"e\":4,\"f\":5,\"g\":6,\"h\":7,\"i\":8,\"j\":9,\"k\":10,"
                      "\"l\":11,\"m\":12,\"n\":13,\"o\":14,\"p\":15,\"q\":16,\"r\":17,\"s\":18,\"assistant\":19}");
    put("merges.txt", "#version: 0.2\na b\nc d\n");
    put("tokenizer_config.json",
        "{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"added_tokens_decoder\":{"
        "\"20\":{\"content\":\"<|endoftext|>\",\"special\":true},"
        "\"21\":{\"content\":\"<|im_start|>\",\"special\":true},"
        "\"22\":{\"content\":\"<|im_end|>\",\"special\":true},\"23\":{\"content\":\"<tts_pad>\",\"special\":true}}}");
}

/* model: q_proj [4,4], norm [4], text_embedding [24,4], cp head [3,4], speaker fc [2,6,1] (BF16).
 * codec: conv [2,3,7], codebook [5,2] (F32; I32 of the same size when `codec_wrong`). Values are distinct. */
static int write_sources(int codec_wrong)
{
    static uint16_t q[16], norm[4], emb[96], head[12], fc[12];
    static float conv[42], cb[10];
    for (int i = 0; i < 96; i++) {
        if (i < 16)
            q[i] = (uint16_t)(0x3f80 + i);
        if (i < 4)
            norm[i] = (uint16_t)(0x4000 + i);
        emb[i] = (uint16_t)(0x3c00 + i);
        if (i < 12) {
            head[i] = (uint16_t)(0x4100 + i);
            fc[i] = (uint16_t)(0x4200 + i);
        }
        if (i < 42)
            conv[i] = 0.5f + (float)i;
        if (i < 10)
            cb[i] = -1.0f - (float)i;
    }
    int64_t sq[] = { 4, 4 }, sn[] = { 4 }, se[] = { 24, 4 }, sh[] = { 3, 4 }, sf[] = { 2, 6, 1 };
    int64_t sc[] = { 2, 3, 7 }, sb[] = { 5, 2 };
    fs_writer *a = fs_writer_new(), *b = fs_writer_new();
    fs_writer_add_tensor(a, "talker.model.layers.0.self_attn.q_proj.weight", FS_DTYPE_BF16, sq, 2, q);
    fs_writer_add_tensor(a, "talker.model.norm.weight", FS_DTYPE_BF16, sn, 1, norm);
    fs_writer_add_tensor(a, "talker.model.text_embedding.weight", FS_DTYPE_BF16, se, 2, emb);
    fs_writer_add_tensor(a, "talker.code_predictor.lm_head.0.weight", FS_DTYPE_BF16, sh, 2, head);
    fs_writer_add_tensor(a, "speaker_encoder.fc.weight", FS_DTYPE_BF16, sf, 3, fc);
    fs_writer_add_tensor(a, "talker.model.codec_embedding.weight", FS_DTYPE_BF16, sh, 2, head);
    fs_writer_add_tensor(a, "talker.codec_head.weight", FS_DTYPE_BF16, sh, 2, fc);
    fs_writer_add_tensor(b, "decoder.decoder.0.conv.weight", FS_DTYPE_F32, sc, 3, conv);
    if (codec_wrong)
        fs_writer_add_tensor(b, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", FS_DTYPE_I32, sb,
                             2, cb);
    else
        fs_writer_add_tensor(b, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", FS_DTYPE_F32, sb,
                             2, cb);
    int ok = fs_writer_save(a, DIR "/model.safetensors") &&
             fs_writer_save(b, DIR "/speech_tokenizer/model.safetensors");
    fs_writer_free(a);
    fs_writer_free(b);
    return ok ? 0 : -1;
}

static int convert(void)
{
    pn_q3tts_conv_opts o = { .model_dir = DIR, .out = DIR "/out.gguf", .source = "test/repo@abc" };
    return pn_qwen3tts_convert(&o);
}

static void check_output(void)
{
    pn_gguf_file *g = pn_gguf_open(DIR "/out.gguf");
    CHECK(g != NULL);
    if (!g)
        return;
    CHECK(strcmp(pn_gguf_get_str(g, "general.architecture"), "qwen3tts") == 0);
    CHECK(g->n_tensors == 9);
    pn_gguf_tensor_info *q = pn_gguf_find_tensor(g, "blk.0.attn_q.weight");
    CHECK(q && q->type == GGUF_QUANT_BF16 && q->n_dims == 2 && q->dims[0] == 4 && q->dims[1] == 4);
    const uint16_t *qd = pn_gguf_tensor_data(g, "blk.0.attn_q.weight");
    CHECK(qd && qd[0] == 0x3f80 && qd[15] == 0x3f8f);
    CHECK(pn_gguf_find_tensor(g, "output_norm.weight") != NULL);
    CHECK(pn_gguf_find_tensor(g, "talker.model.layers.0.self_attn.q_proj.weight") == NULL);
    const uint16_t *te = pn_gguf_tensor_data(g, "token_embd.weight"), *ow = pn_gguf_tensor_data(g, "output.weight");
    CHECK(te && te[11] == 0x410b && ow && ow[0] == 0x4200);
    CHECK(pn_gguf_find_tensor(g, "talker.codec_head.weight") == NULL);
    pn_gguf_tensor_info *emb = pn_gguf_find_tensor(g, "talker.model.text_embedding.weight");
    CHECK(emb && emb->dims[0] == 4 && emb->dims[1] == 24);
    const uint16_t *hd = pn_gguf_tensor_data(g, "talker.code_predictor.lm_head.0.weight");
    CHECK(hd && hd[11] == 0x410b);
    pn_gguf_tensor_info *fc = pn_gguf_find_tensor(g, "speaker_encoder.fc.weight");
    CHECK(fc && fc->n_dims == 3 && fc->dims[0] == 1 && fc->dims[1] == 6 && fc->dims[2] == 2);
    pn_gguf_tensor_info *conv = pn_gguf_find_tensor(g, "codec.decoder.decoder.0.conv.weight");
    CHECK(conv && conv->type == GGUF_QUANT_F32 && conv->n_dims == 3 && conv->dims[0] == 7 && conv->dims[1] == 3 &&
          conv->dims[2] == 2);
    const float *cd = pn_gguf_tensor_data(g, "codec.decoder.decoder.0.conv.weight");
    CHECK(cd && cd[0] == 0.5f && cd[41] == 41.5f);
    const float *cb = pn_gguf_tensor_data(g, "codec.decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum");
    CHECK(cb && cb[9] == -10.0f);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.block_count", 0) == 28);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.attention.head_count_kv", 0) == 8);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.rope.dimension_count", 0) == 128);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.vocab_size", 0) == 3072);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.cp.block_count", 0) == 5);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.cp.embedding_length", 0) == 1024);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.codec.eos", 0) == 2150);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.codec.think_eos", 0) == 2157);
    CHECK(pn_gguf_get_arr_n(g, "qwen3tts.codec.language_names") == 2);
    pn_gguf_arr *lid = pn_gguf_get_arr(g, "qwen3tts.codec.language_ids");
    CHECK(lid && lid->n == 2 && ((int32_t *)lid->data)[1] == 2050);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.token.tts_pad", 0) == 32);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.token.im_start", 0) == 21);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.token.assistant", 0) == 19);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.speaker.embedding_length", 0) == 2048);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.cp.sampling.top_k", 0) == 40);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.sampling.max_new_tokens", 0) == 8192);
    const char *cfg = pn_gguf_get_str(g, "qwen3tts.codec.config_json");
    CHECK(cfg && strstr(cfg, "qwen3_tts_tokenizer_12hz") != NULL);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.codec.decoder_dim", 0) == 1536);
    CHECK(pn_gguf_get_u32(g, "qwen3tts.codec.attention.sliding_window", 0) == 72);
    pn_gguf_arr *rates = pn_gguf_get_arr(g, "qwen3tts.codec.upsample_rates");
    CHECK(rates && rates->n == 4 && ((int32_t *)rates->data)[3] == 3);
    CHECK(pn_gguf_get_str(g, "qwen3tts.config_json") != NULL);
    CHECK(pn_gguf_get_arr_n(g, "tokenizer.ggml.tokens") == 24);
    CHECK(pn_gguf_get_arr_n(g, "qwen3tts.source.sha256") == 2);
    pn_gguf_close(g);
}

int main(void)
{
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    mkdir(DIR "/speech_tokenizer", 0755);
    write_json_files();
    CHECK(write_sources(0) == 0);
    CHECK(convert() == 0);
    check_output();
    CHECK(write_sources(1) == 0);
    CHECK(convert() != 0);   /* an I32 codec tensor (F32-sized: only the dtype check refuses it) */
    CHECK(write_sources(0) == 0);
    put("speech_tokenizer/config.json", "{\"model_type\":\"qwen3_tts_tokenizer_12hz\"}");
    CHECK(convert() != 0);   /* no decoder_config */
    write_json_files();
    remove(DIR "/speech_tokenizer/model.safetensors");
    CHECK(convert() != 0);   /* no codec file */
    if (failures) {
        fprintf(stderr, "test_qwen3tts_convert: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3tts_convert: ok\n");
    return 0;
}
