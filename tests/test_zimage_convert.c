/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_zimage_convert.c
 * @brief  Z-Image converter on a tiny synthetic diffusers checkpoint: GGUF names and dims,
 *         F32 sources narrowed to their exact bf16 bits, BF16 sources copied, the text encoder's
 *         last layer dropped (its final norm kept under the llama.cpp name), tokenizer (pair-form merges, padding), metadata,
 *         provenance sha256, and refusal of an F32 value bf16 cannot hold.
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
#include "safetensors/safetensors.h"
#include "tt/convert/ft_sha256.h"

#include "../src/convert/zimage_convert.h"
#include "../src/formats/gguf.h"

#define ROOT "build/test_zimage_convert"

static float f32_of(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void write_text(const char *rel, const char *text) {
    char path[512];
    snprintf(path, sizeof(path), "%s/hf/%s", ROOT, rel);
    FILE *f = fopen(path, "w");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

static void write_configs(void) {
    write_text("transformer/config.json",
               "{\"dim\":2,\"n_layers\":1,\"n_refiner_layers\":1,\"n_heads\":1,\"n_kv_heads\":1,\"in_channels\":1,"
               "\"cap_feat_dim\":2,\"rope_theta\":256.0,\"t_scale\":1000.0,\"norm_eps\":1e-05,"
               "\"axes_dims\":[32,48,48],\"axes_lens\":[1536,512,512],\"all_patch_size\":[2]}");
    write_text("text_encoder/config.json",
               "{\"num_hidden_layers\":2,\"hidden_size\":2,\"intermediate_size\":4,\"num_attention_heads\":1,"
               "\"num_key_value_heads\":1,\"head_dim\":2,\"vocab_size\":9,\"max_position_embeddings\":64,"
               "\"rope_theta\":1000000,\"rms_norm_eps\":1e-06,\"tie_word_embeddings\":true}");
    write_text("vae/config.json",
               "{\"block_out_channels\":[2,2,2,2],\"layers_per_block\":2,\"latent_channels\":1,\"in_channels\":3,"
               "\"norm_num_groups\":1,\"scaling_factor\":0.3611,\"shift_factor\":0.1159,\"use_quant_conv\":false,"
               "\"use_post_quant_conv\":false,\"mid_block_add_attention\":true}");
    write_text("scheduler/scheduler_config.json",
               "{\"num_train_timesteps\":1000,\"use_dynamic_shifting\":false,\"shift\":3.0}");
    write_text("tokenizer/tokenizer.json",
               "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0,\"b\":1,\"ab\":2,\"c\":3,\"d\":4,\"cd\":5},"
               "\"merges\":[[\"a\",\"b\"],[\"c\",\"d\"]]},\"added_tokens\":["
               "{\"id\":6,\"content\":\"<|endoftext|>\",\"special\":true},"
               "{\"id\":7,\"content\":\"<|im_end|>\",\"special\":true}]}");
    write_text("tokenizer/tokenizer_config.json",
               "{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"chat_template\":\"TMPL\"}");
}

/* The checkpoint; `inexact` sets one low bit in an F32 DiT value. */
static int write_checkpoint(int inexact) {
    mkdir("build", 0755);
    static const char *const dirs[] = { "", "/hf", "/hf/transformer", "/hf/text_encoder", "/hf/vae",
                                        "/hf/tokenizer", "/hf/scheduler" };
    for (size_t i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++) {
        char d[256];
        snprintf(d, sizeof(d), "%s%s", ROOT, dirs[i]);
        mkdir(d, 0755);
    }
    write_configs();
    float xe[8], q[4], fb[2] = { f32_of(0x3f800000u), f32_of(0xc0000000u) };
    for (int i = 0; i < 8; i++)
        xe[i] = f32_of(0x3f800000u + ((uint32_t)i << 16));
    for (int i = 0; i < 4; i++)
        q[i] = f32_of(0x40000000u + ((uint32_t)i << 16));
    if (inexact)
        q[2] = f32_of(0x40020001u);
    uint16_t emb[18], tq[4], up[8], nrm[2] = { 0x3f80u, 0x3f80u }, conv[18];
    for (int i = 0; i < 18; i++)
        emb[i] = conv[i] = (uint16_t)(0x3c00u + i);
    for (int i = 0; i < 4; i++)
        tq[i] = (uint16_t)(0x4100u + i);
    for (int i = 0; i < 8; i++)
        up[i] = (uint16_t)(0x4200u + i);
    const int64_t s42[2] = { 4, 2 }, s22[2] = { 2, 2 }, s2[1] = { 2 }, s92[2] = { 9, 2 }, s42b[2] = { 4, 2 },
                  s2133[4] = { 2, 1, 3, 3 };
    fs_writer *a = fs_writer_new(), *b = fs_writer_new(), *t = fs_writer_new(), *v = fs_writer_new();
    fs_writer_add_tensor(a, "all_x_embedder.2-1.weight", FS_DTYPE_F32, s42, 2, xe);
    fs_writer_add_tensor(a, "layers.0.attention.to_q.weight", FS_DTYPE_F32, s22, 2, q);
    fs_writer_add_tensor(b, "all_final_layer.2-1.linear.bias", FS_DTYPE_F32, s2, 1, fb);
    fs_writer_add_tensor(t, "model.embed_tokens.weight", FS_DTYPE_BF16, s92, 2, emb);
    fs_writer_add_tensor(t, "model.layers.0.self_attn.q_proj.weight", FS_DTYPE_BF16, s22, 2, tq);
    fs_writer_add_tensor(t, "model.layers.1.mlp.up_proj.weight", FS_DTYPE_BF16, s42b, 2, up);
    fs_writer_add_tensor(t, "model.norm.weight", FS_DTYPE_BF16, s2, 1, nrm);
    fs_writer_add_tensor(v, "decoder.conv_in.weight", FS_DTYPE_BF16, s2133, 4, conv);
    int ok = fs_writer_save(a, ROOT "/hf/transformer/diffusion_pytorch_model-00001-of-00002.safetensors") &&
             fs_writer_save(b, ROOT "/hf/transformer/diffusion_pytorch_model-00002-of-00002.safetensors") &&
             fs_writer_save(t, ROOT "/hf/text_encoder/model.safetensors") &&
             fs_writer_save(v, ROOT "/hf/vae/diffusion_pytorch_model.safetensors");
    fs_writer_free(a);
    fs_writer_free(b);
    fs_writer_free(t);
    fs_writer_free(v);
    return ok ? 0 : -1;
}

static int convert(int skip_sha) {
    pn_zimconv_opts o = { ROOT "/hf", ROOT "/out.gguf", "Org/Model", "abc123", 0, skip_sha };
    return pn_zimage_convert(&o);
}

/* An array string (length-prefixed, not NUL-terminated) equals `want`. */
static int arr_str_is(pn_gguf_arr *arr, uint64_t idx, const char *want) {
    const char *s = pn_gguf_arr_str(arr, idx);
    uint64_t len = 0;
    if (!s)
        return 0;
    memcpy(&len, s - 8, sizeof(len));
    return len == strlen(want) && memcmp(s, want, len) == 0;
}

static int tensor_is(pn_gguf_file *g, const char *name, uint32_t nd, uint64_t d0, uint64_t d1, const void *bytes,
                     size_t n) {
    pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, name);
    const void *data = t ? pn_gguf_tensor_data(g, name) : NULL;
    return t && data && t->n_dims == nd && t->dims[0] == d0 && (nd < 2 || t->dims[1] == d1) &&
           t->type == GGUF_QUANT_BF16 && memcmp(data, bytes, n) == 0;
}

static void test_convert_layout(void) {
    ASSERT_INT_EQ(0, write_checkpoint(0));
    ASSERT_INT_EQ(0, convert(0));
    pn_gguf_file *g = pn_gguf_open(ROOT "/out.gguf");
    ASSERT_NOT_NULL(g);
    uint16_t xe[8], q[4], fb[2] = { 0x3f80u, 0xc000u }, emb[18], tq[4];
    for (int i = 0; i < 8; i++)
        xe[i] = (uint16_t)(0x3f80u + i);
    for (int i = 0; i < 4; i++) {
        q[i] = (uint16_t)(0x4000u + i);
        tq[i] = (uint16_t)(0x4100u + i);
    }
    for (int i = 0; i < 18; i++)
        emb[i] = (uint16_t)(0x3c00u + i);
    ASSERT_INT_EQ(7, (int)g->n_tensors);
    ASSERT_TRUE(tensor_is(g, "dit.x_embedder.weight", 2, 2, 4, xe, sizeof(xe)));
    ASSERT_TRUE(tensor_is(g, "dit.layers.0.attention.to_q.weight", 2, 2, 2, q, sizeof(q)));
    ASSERT_TRUE(tensor_is(g, "dit.final_layer.linear.bias", 1, 2, 0, fb, sizeof(fb)));
    ASSERT_TRUE(tensor_is(g, "token_embd.weight", 2, 2, 9, emb, sizeof(emb)));
    ASSERT_TRUE(tensor_is(g, "blk.0.attn_q.weight", 2, 2, 2, tq, sizeof(tq)));
    ASSERT_NULL(pn_gguf_find_tensor(g, "blk.1.ffn_up.weight"));
    ASSERT_NOT_NULL(pn_gguf_find_tensor(g, "output_norm.weight"));
    pn_gguf_tensor_info *conv = pn_gguf_find_tensor(g, "vae.decoder.conv_in.weight");
    ASSERT_TRUE(conv && conv->n_dims == 4 && conv->dims[0] == 3 && conv->dims[2] == 1 && conv->dims[3] == 2);
    pn_gguf_close(g);
}

static void test_convert_metadata(void) {
    pn_gguf_file *g = pn_gguf_open(ROOT "/out.gguf");
    ASSERT_NOT_NULL(g);
    ASSERT_STR_EQ("zimage", pn_gguf_get_str(g, "general.architecture"));
    ASSERT_INT_EQ(1, (int)pn_gguf_get_u32(g, "zimage.te.block_count", 0));
    ASSERT_INT_EQ(2, (int)pn_gguf_get_u32(g, "zimage.te.source_block_count", 0));
    ASSERT_INT_EQ(8, (int)pn_gguf_get_u32(g, "zimage.sched.steps", 0));
    ASSERT_FLT_EQ(3.0f, pn_gguf_get_f32(g, "zimage.sched.shift", 0));
    ASSERT_FLT_EQ(0.3611f, pn_gguf_get_f32(g, "zimage.vae.scaling_factor", 0));
    ASSERT_INT_EQ(7, (int)pn_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", 0));
    ASSERT_INT_EQ(6, (int)pn_gguf_get_u32(g, "tokenizer.ggml.padding_token_id", 0));
    ASSERT_STR_EQ("TMPL", pn_gguf_get_str(g, "tokenizer.chat_template"));
    ASSERT_STR_EQ("abc123", pn_gguf_get_str(g, "zimage.source.revision"));
    pn_gguf_arr *tok = pn_gguf_get_arr(g, "tokenizer.ggml.tokens");
    pn_gguf_arr *mg = pn_gguf_get_arr(g, "tokenizer.ggml.merges");
    ASSERT_INT_EQ(9, (int)pn_gguf_get_arr_n(g, "tokenizer.ggml.tokens"));
    ASSERT_TRUE(arr_str_is(tok, 8, "[PAD8]"));
    ASSERT_TRUE(arr_str_is(tok, 7, "<|im_end|>"));
    ASSERT_TRUE(arr_str_is(mg, 1, "c d"));
    pn_gguf_arr *files = pn_gguf_get_arr(g, "zimage.source.files");
    pn_gguf_arr *sums = pn_gguf_get_arr(g, "zimage.source.sha256");
    ASSERT_TRUE(arr_str_is(files, 0, "transformer/config.json"));
    FILE *f = fopen(ROOT "/hf/transformer/config.json", "rb");
    char buf[4096], hex[2 * FT_SHA256_BYTES + 1];
    size_t n = f ? fread(buf, 1, sizeof(buf), f) : 0;
    if (f)
        fclose(f);
    unsigned char dig[FT_SHA256_BYTES];
    ft_sha256(buf, n, dig);
    ft_sha256_hex(dig, hex);
    ASSERT_TRUE(arr_str_is(sums, 0, hex));
    pn_gguf_close(g);
}

static void test_convert_refuses_inexact(void) {
    ASSERT_INT_EQ(0, write_checkpoint(1));
    ASSERT_INT_EQ(-1, convert(1));
}

int main(void) {
    printf("Z-Image converter tests\n");
    RUN_TEST(convert_layout);
    RUN_TEST(convert_metadata);
    RUN_TEST(convert_refuses_inexact);
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}
