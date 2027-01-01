/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * voicechat_convert_fixture.inc: a synthetic VoiceChat checkpoint for test_voicechat_convert.c. Two LLM layers
 * ("M*": one Mamba-2, one attention), hidden 8, vocab 40 (ids 31-39 empty), Mamba heads 2 x 2, groups 1, state 2
 * (in_proj rows z 4 + xBC 8 + dt 2), a few encoder / RNN-T / TTS / codec tensors, three I64 buffers, the
 * tokenizers. Written under DIR/vc (the checkpoint) and DIR/llm (the LLM tokenizer folder).
 */

#define FX_D 8
#define FX_VOCAB 40

static void fx_put(const char *rel, const char *text)
{
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", DIR, rel);
    FILE *f = fopen(path, "wb");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

static const char fx_cfg[] =
    "{\"data\":{\"frame_length\":0.08,\"source_sample_rate\":16000,\"target_sample_rate\":22050},"
    "\"model\":{\"stt\":{\"model\":{\"duplex_text_channel_weight\":1.0,\"duplex_user_channel_weight\":1.0,"
    "\"duplex_function_channel_weight\":2.0,\"delay_text_channel_by\":2,\"perception\":{"
    "\"encoder\":{\"d_model\":3,\"n_layers\":1,\"n_heads\":1,\"ff_expansion_factor\":4,\"conv_kernel_size\":9,"
    "\"subsampling_factor\":8,\"subsampling_conv_channels\":2,\"feat_in\":2,\"att_context_size\":[70,0]},"
    "\"preprocessor\":{\"sample_rate\":16000,\"n_fft\":512,\"features\":2,\"window_size\":0.025,"
    "\"window_stride\":0.01}}}},"
    "\"speech_generation\":{\"model\":{\"inference_guidance_scale\":0.2,\"inference_top_p_or_k\":0.95,"
    "\"inference_noise_scale\":0.001,\"codec_config\":{\"wav_to_token_ratio\":1764,\"n_fft\":16,\"hop_length\":4,"
    "\"kernel_size\":7},\"tts_config\":{\"num_quantizers\":2,\"codebook_size\":3,\"latent_size\":2,"
    "\"exponent\":3.0,\"backbone_config\":{\"num_hidden_layers\":1,\"hidden_size\":4,\"intermediate_size\":8,"
    "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":2,\"sliding_window\":7500},"
    "\"cas_config\":{\"backbone_config\":{\"encoder\":{\"num_hidden_layers\":1,\"num_attention_heads\":2,"
    "\"head_dim\":2}}},\"mog_head_config\":{\"num_predictions\":3,\"low_rank\":2,\"num_layers\":1,"
    "\"eps\":1e-06,\"min_log_std\":-4.0}}}}}}";

static const char fx_llm_cfg[] =
    "{\"num_hidden_layers\":2,\"hidden_size\":8,\"vocab_size\":40,\"intermediate_size\":16,"
    "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":4,\"rms_norm_eps\":1e-05,\"conv_kernel\":4,"
    "\"ssm_state_size\":2,\"n_groups\":1,\"mamba_num_heads\":2,\"mamba_head_dim\":2,\"chunk_size\":128,"
    "\"hybrid_override_pattern\":\"M*\"}";

/* vocab: ids 0-22 the added specials, 23-30 normal tokens (6 single characters), 31-39 empty */
static void fx_tokenizer(void)
{
    char buf[4096], *p = buf;
    p += sprintf(p, "{\"added_tokens\":[");
    for (int i = 0; i <= 22; i++) {
        const char *s = i == 0 ? "<unk>" : i == 1 ? "<s>" : i == 2 ? "</s>" : NULL;
        char tmp[32];
        snprintf(tmp, sizeof(tmp), "<SPECIAL_%d>", i);
        p += sprintf(p, "%s{\"id\":%d,\"content\":\"%s\",\"special\":true}", i ? "," : "", i, s ? s : tmp);
    }
    p += sprintf(p, "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    for (int i = 0; i <= 22; i++) {
        const char *s = i == 0 ? "<unk>" : i == 1 ? "<s>" : i == 2 ? "</s>" : NULL;
        char tmp[32];
        snprintf(tmp, sizeof(tmp), "<SPECIAL_%d>", i);
        p += sprintf(p, "\"%s\":%d,", s ? s : tmp, i);
    }
    p += sprintf(p, "\"^\":23,\"$\":24,\"a\":25,\"b\":26,\"ab\":27,\"\\u0120a\":28,\"\\u00e9\":29,\"\\u0120\":30},"
                    "\"merges\":[[\"a\",\"b\"],[\"\\u0120\",\"a\"]]}}");
    fx_put("llm/tokenizer.json", buf);
}

static float fx_vals[4096];

static void fx_add(fs_writer *w, const char *name, int ndim, int64_t a, int64_t b, int64_t c)
{
    int64_t shape[3] = {a, b, c};
    fs_writer_add_tensor(w, name, FS_DTYPE_F32, shape, ndim, fx_vals);
}

static void fx_add_i64(fs_writer *w, const char *name, int ndim, int64_t n, const int64_t *v)
{
    fs_writer_add_tensor(w, name, FS_DTYPE_I64, &n, ndim, v);
}

/* Values: a ramp with bf16 ties and near-ties mixed in (index 1, 2, 3). */
static void fx_values(void)
{
    static const uint32_t ties[3] = {0x3f808000u, 0x3f818000u, 0xbf80c000u};
    for (int i = 0; i < 4096; i++)
        fx_vals[i] = 0.001f * (float)(i % 97) - 0.03f;
    for (int i = 0; i < 3; i++)
        memcpy(&fx_vals[i + 1], &ties[i], 4);
}

static int fx_write(const char *drop, const char *extra, int in_proj_rows)
{
    static const int64_t codes[3] = {1024, 1025, 1026}, silence[2] = {7, 9}, pad = 40;
    fx_values();
    mkdir(DIR, 0755);
    mkdir(DIR "/vc", 0755);
    mkdir(DIR "/vc/rnnt_tokenizer", 0755);
    mkdir(DIR "/llm", 0755);
    fx_put("vc/config.json", fx_cfg);
    fx_put("vc/rnnt_tokenizer/tokenizer.model", "\x0a\x05<unk>sentencepiece-bytes");
    fx_put("vc/rnnt_tokenizer/vocab.json", "[\"<unk>\", \"\\u2581t\", \"in\"]");
    fx_put("llm/config.json", fx_llm_cfg);
    fx_tokenizer();
    fs_writer *w = fs_writer_new();
    struct {
        const char *name;
        int ndim;
        int64_t a, b, c;
    } t[] = {
        {"stt_model.llm.layers.0.norm.weight", 1, FX_D, 0, 0},
        {"stt_model.llm.layers.0.mixer.in_proj.weight", 2, 14, FX_D, 0},
        {"stt_model.llm.layers.0.mixer.conv1d.weight", 3, 8, 1, 4},
        {"stt_model.llm.layers.0.mixer.conv1d.bias", 1, 8, 0, 0},
        {"stt_model.llm.layers.0.mixer.dt_bias", 1, 2, 0, 0},
        {"stt_model.llm.layers.0.mixer.A_log", 1, 2, 0, 0},
        {"stt_model.llm.layers.0.mixer.D", 1, 2, 0, 0},
        {"stt_model.llm.layers.0.mixer.norm.weight", 1, 4, 0, 0},
        {"stt_model.llm.layers.0.mixer.out_proj.weight", 2, FX_D, 4, 0},
        {"stt_model.llm.layers.1.norm.weight", 1, FX_D, 0, 0},
        {"stt_model.llm.layers.1.mixer.q_proj.weight", 2, 8, FX_D, 0},
        {"stt_model.llm.layers.1.mixer.k_proj.weight", 2, 4, FX_D, 0},
        {"stt_model.llm.layers.1.mixer.v_proj.weight", 2, 4, FX_D, 0},
        {"stt_model.llm.layers.1.mixer.o_proj.weight", 2, FX_D, 8, 0},
        {"stt_model.llm.norm_f.weight", 1, FX_D, 0, 0},
        {"stt_model.embed_tokens.weight", 2, FX_VOCAB, FX_D, 0},
        {"stt_model.lm_head.weight", 2, FX_VOCAB, FX_D, 0},
        {"stt_model.function_head.weight", 2, FX_VOCAB, FX_D, 0},
        {"stt_model.perception.encoder.layers.0.norm_out.weight", 1, 3, 0, 0},
        {"stt_model.perception.proj.weight", 2, FX_D, 3, 0},
        {"stt_model.perception.preprocessor.featurizer.fb", 3, 1, 2, 3},
        {"stt_model.rnnt_joint.enc.weight", 2, 2, 3, 0},
        {"tts_model.tts_model.embed_subword.embed_tokens.weight", 2, 7, 4, 0},
        {"tts_model.tts_model.rvq_embs", 3, 2, 3, 2},
        {"tts_model.tts_model.gated_fusion_audio_text.residual_scale", 0, 0, 0, 0},
        {"tts_model.audio_prompt_latents.Aria", 3, 1, 2, 4},
        {"tts_model.audio_codec.decoder.layers.0.weight", 3, 2, 3, 2},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        if (drop && strcmp(drop, t[i].name) == 0)
            continue;
        int64_t a = t[i].a;
        if (strstr(t[i].name, "in_proj"))
            a = in_proj_rows;
        fx_add(w, t[i].name, t[i].ndim, a, t[i].b, t[i].c);
    }
    if (extra)
        fx_add(w, extra, 1, 2, 0, 0);
    fx_add_i64(w, "tts_model._control_codes", 1, 3, codes);
    fx_add_i64(w, "tts_model.codec_silence_tokens", 1, 2, silence);
    fx_add_i64(w, "tts_model.tts_model.embed_subword.bos_eos_emb.pad_tensor", 0, 1, &pad);
    int ok = fs_writer_save(w, DIR "/vc/model.safetensors");
    fs_writer_free(w);
    return ok ? 0 : -1;
}
