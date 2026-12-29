/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert_fixtures.inc
 * @brief  The synthetic ACE-Step checkpoint of test_acestep_convert.c: four part folders with config.json,
 *         BF16 safetensors, the silence latent and the Qwen3 tokenizer files.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */

static float *silence_src;

static const char *dit_cfg =
    "{\"hidden_size\":4,\"intermediate_size\":6,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
    "\"head_dim\":2,\"num_hidden_layers\":2,\"num_audio_decoder_hidden_layers\":2,"
    "\"num_lyric_encoder_hidden_layers\":1,\"num_timbre_encoder_hidden_layers\":1,"
    "\"num_attention_pooler_hidden_layers\":1,\"in_channels\":3,\"audio_acoustic_hidden_dim\":2,"
    "\"text_hidden_dim\":2,\"timbre_hidden_dim\":2,\"timbre_fix_frame\":750,\"patch_size\":2,"
    "\"pool_window_size\":5,\"sliding_window\":128,\"fsq_dim\":4,\"fsq_input_num_quantizers\":1,"
    "\"max_position_embeddings\":32768,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"is_turbo\":true,"
    "\"model_version\":\"turbo\",\"layer_types\":[\"sliding_attention\",\"full_attention\"],"
    "\"fsq_input_levels\":[8,8,8,5,5,5]}";

static const char *qwen3_cfg_fmt =
    "{\"num_hidden_layers\":1,\"hidden_size\":4,\"intermediate_size\":6,\"num_attention_heads\":2,"
    "\"num_key_value_heads\":1,\"head_dim\":2,\"max_position_embeddings\":4096,\"vocab_size\":24,"
    "\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,\"tie_word_embeddings\":%s}";

static void write_qwen3_part(const char *sub)
{
    char rel[256], dir[256], cfg[512];
    snprintf(dir, sizeof(dir), HF "/%s", sub);
    mkdir(dir, 0755);
    snprintf(rel, sizeof(rel), "%s/config.json", sub);
    snprintf(cfg, sizeof(cfg), qwen3_cfg_fmt, "true");
    put(rel, cfg);
    snprintf(rel, sizeof(rel), "%s/vocab.json", sub);
    put(rel, "{\"a\":0,\"b\":1,\"c\":2,\"d\":3,\"e\":4,\"f\":5,\"g\":6,\"h\":7,\"i\":8,\"j\":9,\"k\":10,\"l\":11,"
             "\"m\":12,\"n\":13,\"o\":14,\"p\":15,\"q\":16,\"r\":17,\"s\":18,\"t\":19}");
    snprintf(rel, sizeof(rel), "%s/merges.txt", sub);
    put(rel, "#version: 0.2\na b\nc d\n");
    snprintf(rel, sizeof(rel), "%s/tokenizer_config.json", sub);
    put(rel, "{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"added_tokens_decoder\":{"
             "\"20\":{\"content\":\"<|endoftext|>\",\"special\":true},\"21\":{\"content\":\"<|im_start|>\","
             "\"special\":true},\"22\":{\"content\":\"<|im_end|>\",\"special\":true},"
             "\"23\":{\"content\":\"<|audio_code_0|>\",\"special\":false}}}");
    const char *names[4] = {"embed_tokens.weight", "layers.0.self_attn.q_proj.weight",
                            "layers.0.mlp.down_proj.weight", "norm.weight"};
    const int64_t shapes[4][3] = {{24, 4, 0}, {4, 4, 0}, {4, 6, 0}, {4, 0, 0}};
    const int nd[4] = {2, 2, 2, 1};
    snprintf(rel, sizeof(rel), "%s/model.safetensors", sub);
    write_st(rel, names, shapes, nd, NULL, 4);
}

static void write_fixtures(void)
{
    mkdir(HF "/acestep-v15-turbo", 0755);
    mkdir(HF "/vae", 0755);
    put("acestep-v15-turbo/config.json", dit_cfg);
    const char *dn[3] = {"decoder.proj_in.1.weight", "null_condition_emb", "encoder.text_projector.weight"};
    const int64_t ds[3][3] = {{4, 3, 2}, {1, 1, 4}, {4, 2, 0}};
    const int dd[3] = {3, 3, 2};
    write_st("acestep-v15-turbo/model.safetensors", dn, ds, dd, NULL, 3);
    silence_src = malloc(SIL_N * sizeof(float));
    for (size_t i = 0; i < SIL_N; i++)
        silence_src[i] = (float)i * 1e-4f - 3.0f;
    write_silence(silence_src);
    put("vae/config.json", "{\"audio_channels\":2,\"decoder_channels\":128,\"decoder_input_channels\":64,"
                           "\"encoder_hidden_size\":128,\"sampling_rate\":48000,\"channel_multiples\":[1,2,4,8,16],"
                           "\"downsampling_ratios\":[2,4,4,6,10]}");
    const char *vn[4] = {"decoder.conv1.weight_g", "decoder.conv1.weight_v", "decoder.conv1.bias",
                         "decoder.snake1.alpha"};
    const int64_t vs[4][3] = {{2, 1, 1}, {2, 3, 2}, {2, 0, 0}, {1, 2, 1}};
    const int vd[4] = {3, 3, 1, 3};
    write_st("vae/diffusion_pytorch_model.safetensors", vn, vs, vd, NULL, 4);
    write_qwen3_part("acestep-5Hz-lm-1.7B");
    write_qwen3_part("Qwen3-Embedding-0.6B");
}
