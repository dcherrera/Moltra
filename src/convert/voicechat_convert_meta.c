/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert_meta.c
 * @brief  The VoiceChat GGUF's metadata: hyper-parameters read from the two config.json files, the reference
 *         code's constants no config holds (NeMo mel front end, conformer macaron factor, transformers 4.56.0
 *         Gemma 3 / T5Gemma defaults the TTS leaves unset, the RVQ unmasking steps), the special token ids looked
 *         up by their strings, the I64 buffers as int32 arrays, provenance and source sha256s.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "voicechat_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"

#define ENC "model.stt.model.perception.encoder."
#define MEL "model.stt.model.perception.preprocessor."
#define STT "model.stt.model."
#define TTS "model.speech_generation.model."
#define TTSC "model.speech_generation.model.tts_config."
#define CODEC "model.speech_generation.model.codec_config."

/* A config number (dotted path) or an error naming it. */
static int num(const jr_value *root, const char *file, const char *path, double *out)
{
    const jr_value *v = vcc_cfg(root, path);
    if (jr_kind(v) != JR_NUMBER) {
        fprintf(stderr, "voicechat_convert: %s lacks %s\n", file, path);
        return -1;
    }
    *out = jr_as_number(v, 0);
    return 0;
}

typedef struct {
    const char *key, *path;
    int is_float, from_llm;
} vcc_hparam;

/* Copied as read; keys under voicechat. */
static const vcc_hparam hparams[] = {
    {"llm.block_count", "num_hidden_layers", 0, 1},
    {"llm.embedding_length", "hidden_size", 0, 1},
    {"llm.vocab_size", "vocab_size", 0, 1},
    {"llm.feed_forward_length", "intermediate_size", 0, 1},
    {"llm.attention.head_count", "num_attention_heads", 0, 1},
    {"llm.attention.head_count_kv", "num_key_value_heads", 0, 1},
    {"llm.attention.key_length", "head_dim", 0, 1},
    {"llm.attention.layer_norm_rms_epsilon", "rms_norm_eps", 1, 1},
    {"llm.ssm.conv_kernel", "conv_kernel", 0, 1},
    {"llm.ssm.state_size", "ssm_state_size", 0, 1},
    {"llm.ssm.group_count", "n_groups", 0, 1},
    {"llm.ssm.head_count", "mamba_num_heads", 0, 1},
    {"llm.ssm.head_dim", "mamba_head_dim", 0, 1},
    {"llm.ssm.chunk_size", "chunk_size", 0, 1},
    {"frame_length", "data.frame_length", 1, 0},
    {"input_sample_rate", "data.source_sample_rate", 0, 0},
    {"output_sample_rate", "data.target_sample_rate", 0, 0},
    {"fusion.text_weight", STT "duplex_text_channel_weight", 1, 0},
    {"fusion.user_weight", STT "duplex_user_channel_weight", 1, 0},
    {"fusion.function_weight", STT "duplex_function_channel_weight", 1, 0},
    {"text_delay_frames", STT "delay_text_channel_by", 0, 0},
    {"enc.embedding_length", ENC "d_model", 0, 0},
    {"enc.block_count", ENC "n_layers", 0, 0},
    {"enc.attention.head_count", ENC "n_heads", 0, 0},
    {"enc.ff_expansion", ENC "ff_expansion_factor", 0, 0},
    {"enc.conv_kernel", ENC "conv_kernel_size", 0, 0},
    {"enc.subsampling_factor", ENC "subsampling_factor", 0, 0},
    {"enc.subsampling_channels", ENC "subsampling_conv_channels", 0, 0},
    {"enc.feat_in", ENC "feat_in", 0, 0},
    {"enc.att_context_left", ENC "att_context_size.0", 0, 0},
    {"enc.att_context_right", ENC "att_context_size.1", 0, 0},
    {"mel.sample_rate", MEL "sample_rate", 0, 0},
    {"mel.n_fft", MEL "n_fft", 0, 0},
    {"mel.n_mels", MEL "features", 0, 0},
    {"mel.window_size", MEL "window_size", 1, 0},
    {"mel.window_stride", MEL "window_stride", 1, 0},
    {"tts.block_count", TTSC "backbone_config.num_hidden_layers", 0, 0},
    {"tts.embedding_length", TTSC "backbone_config.hidden_size", 0, 0},
    {"tts.feed_forward_length", TTSC "backbone_config.intermediate_size", 0, 0},
    {"tts.attention.head_count", TTSC "backbone_config.num_attention_heads", 0, 0},
    {"tts.attention.head_count_kv", TTSC "backbone_config.num_key_value_heads", 0, 0},
    {"tts.attention.key_length", TTSC "backbone_config.head_dim", 0, 0},
    {"tts.attention.sliding_window", TTSC "backbone_config.sliding_window", 0, 0},
    {"tts.cas.block_count", TTSC "cas_config.backbone_config.encoder.num_hidden_layers", 0, 0},
    {"tts.cas.attention.head_count", TTSC "cas_config.backbone_config.encoder.num_attention_heads", 0, 0},
    {"tts.cas.attention.key_length", TTSC "cas_config.backbone_config.encoder.head_dim", 0, 0},
    {"tts.num_quantizers", TTSC "num_quantizers", 0, 0},
    {"tts.codebook_size", TTSC "codebook_size", 0, 0},
    {"tts.latent_size", TTSC "latent_size", 0, 0},
    {"tts.unmask_exponent", TTSC "exponent", 1, 0},
    {"tts.mog.mixtures", TTSC "mog_head_config.num_predictions", 0, 0},
    {"tts.mog.rank", TTSC "mog_head_config.low_rank", 0, 0},
    {"tts.mog.block_count", TTSC "mog_head_config.num_layers", 0, 0},
    {"tts.mog.eps", TTSC "mog_head_config.eps", 1, 0},
    {"tts.mog.min_log_std", TTSC "mog_head_config.min_log_std", 1, 0},
    {"tts.guidance_scale", TTS "inference_guidance_scale", 1, 0},
    {"tts.top_p_or_k", TTS "inference_top_p_or_k", 1, 0},
    {"tts.noise_scale", TTS "inference_noise_scale", 1, 0},
    {"codec.samples_per_frame", CODEC "wav_to_token_ratio", 0, 0},
    {"codec.n_fft", CODEC "n_fft", 0, 0},
    {"codec.hop_length", CODEC "hop_length", 0, 0},
    {"codec.kernel_size", CODEC "kernel_size", 0, 0},
};

/* Constants of the reference code at its pin (no config holds them; spec §3b, §3f). */
static void pinned(ft_gguf_kv_buffer *kv)
{
    ft_gguf_kv_add_f32(kv, "voicechat.mel.preemph", 0.97f);                /* FilterbankFeatures default */
    ft_gguf_kv_add_f32(kv, "voicechat.mel.log_guard", 1.0f / 16777216.0f); /* log(x + 2^-24) */
    ft_gguf_kv_add_f32(kv, "voicechat.mel.mag_power", 2.0f);
    ft_gguf_kv_add_f32(kv, "voicechat.enc.ff_residual_scale", 0.5f);       /* macaron fc_factor */
    ft_gguf_kv_add_f32(kv, "voicechat.tts.rope_theta", 1000000.0f);        /* Gemma3TextConfig global */
    ft_gguf_kv_add_f32(kv, "voicechat.tts.rope_local_theta", 10000.0f);    /* sliding layers */
    ft_gguf_kv_add_u32(kv, "voicechat.tts.sliding_pattern", 6);            /* layer i full iff (i + 1) % 6 == 0 */
    ft_gguf_kv_add_f32(kv, "voicechat.tts.query_pre_attn_scalar", 256.0f); /* scale 256^-0.5, not head_dim */
    ft_gguf_kv_add_f32(kv, "voicechat.tts.rms_eps", 1e-6f);
    ft_gguf_kv_add_f32(kv, "voicechat.tts.cas.rope_theta", 10000.0f);      /* T5GemmaModuleConfig */
    ft_gguf_kv_add_f32(kv, "voicechat.tts.cas.attn_softcap", 50.0f);
    ft_gguf_kv_add_u32(kv, "voicechat.tts.unmask_iterations", 8);          /* generate_step num_iter */
}

/* The Mamba in_proj row split, in order: z, xBC, dt; must add up to the tensor's rows. */
static int in_proj_split(const vcc_model *m, ft_gguf_kv_buffer *kv)
{
    double heads = 0, hd = 0, groups = 0, state = 0;
    if (num(m->llm_cfg, "LLM config.json", "mamba_num_heads", &heads) ||
        num(m->llm_cfg, "LLM config.json", "mamba_head_dim", &hd) ||
        num(m->llm_cfg, "LLM config.json", "n_groups", &groups) ||
        num(m->llm_cfg, "LLM config.json", "ssm_state_size", &state))
        return -1;
    int32_t split[3] = {(int32_t)(heads * hd), (int32_t)(heads * hd + 2 * groups * state), (int32_t)heads};
    const char *pattern = jr_as_string(jr_object_get(m->llm_cfg, "hybrid_override_pattern"));
    for (int i = 0; pattern && pattern[i]; i++) {
        if (pattern[i] != 'M')
            continue;
        char name[96];
        snprintf(name, sizeof(name), "stt_model.llm.layers.%d.mixer.in_proj.weight", i);
        fs_tensor_info *t = fs_get_info(m->st, name);
        int ok = t && t->ndim == 2 && t->shape[0] == (int64_t)split[0] + split[1] + split[2];
        fs_free_info(t);
        if (!ok) {
            fprintf(stderr, "voicechat_convert: %s rows != z + xBC + dt (%d + %d + %d)\n", name, split[0], split[1],
                    split[2]);
            return -1;
        }
    }
    pn_gguf_kv_add_arr(kv, "voicechat.llm.ssm.in_proj_split", GGUF_TYPE_INT32, split, 3);
    ft_gguf_kv_add_u32(kv, "voicechat.llm.ssm.inner_size", (uint32_t)split[0]);
    return 0;
}

static int token_ids(const vcc_model *m, ft_gguf_kv_buffer *kv)
{
    static const struct {
        const char *key, *text;
    } ids[] = {
        {"tokenizer.ggml.bos_token_id", "<s>"},          {"tokenizer.ggml.eos_token_id", "</s>"},
        {"tokenizer.ggml.padding_token_id", "<SPECIAL_12>"}, {"voicechat.token.sotc", "<SPECIAL_20>"},
        {"voicechat.token.eotc", "<SPECIAL_21>"},        {"voicechat.token.eotr", "<SPECIAL_22>"},
        {"voicechat.token.user_bos", "^"},               {"voicechat.token.user_eos", "$"},
    };
    for (size_t i = 0; i < sizeof(ids) / sizeof(ids[0]); i++) {
        int id = vcc_token_id(m, ids[i].text);
        if (id < 0) {
            fprintf(stderr, "voicechat_convert: tokenizer has no %s\n", ids[i].text);
            return -1;
        }
        ft_gguf_kv_add_u32(kv, ids[i].key, (uint32_t)id);
    }
    return 0;
}

/* The I64 buffers as int32 arrays (every value must fit). */
static int buffers(const vcc_model *m, ft_gguf_kv_buffer *kv)
{
    for (int i = 0; i < m->n_names; i++) {
        fs_tensor_info *t = fs_get_info(m->st, m->names[i]);
        int rc = 0;
        if (t && t->dtype == FS_DTYPE_I64) {
            size_t n = t->data_size / 8;
            const int64_t *v = fs_get_data(m->st, m->names[i]);
            int32_t *w = malloc((n ? n : 1) * sizeof(*w));
            char g[VC_GGUF_NAME_MAX], key[VC_GGUF_NAME_MAX + 16];
            rc = v && w && vcc_gguf_name(m->names[i], g, sizeof(g)) == 0 ? 0 : -1;
            for (size_t k = 0; rc == 0 && k < n; k++) {
                int64_t x;
                memcpy(&x, v + k, 8);
                if (x < INT32_MIN || x > INT32_MAX)
                    rc = -1;
                w[k] = (int32_t)x;
            }
            if (rc == 0) {
                snprintf(key, sizeof(key), "voicechat.buf.%s", g);
                pn_gguf_kv_add_arr(kv, key, GGUF_TYPE_INT32, w, (uint64_t)n);
            } else {
                fprintf(stderr, "voicechat_convert: buffer %s does not fit int32\n", m->names[i]);
            }
            free(w);
        }
        fs_free_info(t);
        if (rc)
            return -1;
    }
    return 0;
}

int vcc_metadata(const vcc_model *m, const pn_vc_conv_opts *o, ft_gguf_kv_buffer *kv)
{
    ft_gguf_kv_add_string(kv, "general.architecture", "voicechat");
    ft_gguf_kv_add_string(kv, "general.name", "NemotronLabs VoiceChat 11B");
    ft_gguf_kv_add_string(kv, "voicechat.profile", "ref");
    for (size_t i = 0; i < sizeof(hparams) / sizeof(hparams[0]); i++) {
        double v = 0;
        char key[96];
        const jr_value *root = hparams[i].from_llm ? m->llm_cfg : m->cfg;
        if (num(root, hparams[i].from_llm ? "LLM config.json" : "config.json", hparams[i].path, &v))
            return -1;
        snprintf(key, sizeof(key), "voicechat.%s", hparams[i].key);
        if (hparams[i].is_float)
            ft_gguf_kv_add_f32(kv, key, (float)v);
        else
            ft_gguf_kv_add_u32(kv, key, (uint32_t)v);
    }
    const char *pattern = jr_as_string(jr_object_get(m->llm_cfg, "hybrid_override_pattern"));
    double layers = 0;
    num(m->llm_cfg, "LLM config.json", "num_hidden_layers", &layers);
    if (!pattern || (double)strlen(pattern) != layers || strspn(pattern, "M-*") != strlen(pattern)) {
        fprintf(stderr, "voicechat_convert: hybrid_override_pattern missing or not %g of M - *\n", layers);
        return -1;
    }
    ft_gguf_kv_add_string(kv, "voicechat.llm.layer_pattern", pattern);
    pinned(kv);
    ft_gguf_kv_add_string(kv, "voicechat.source.repo", o->source ? o->source : "");
    ft_gguf_kv_add_string(kv, "voicechat.source.llm_repo", o->llm_source ? o->llm_source : "");
    ft_gguf_kv_add_string(kv, "voicechat.source.sha256.model", m->sha_model);
    ft_gguf_kv_add_string(kv, "voicechat.source.sha256.config", m->sha_cfg);
    ft_gguf_kv_add_string(kv, "voicechat.source.sha256.rnnt_tokenizer", m->sha_rnnt);
    ft_gguf_kv_add_string(kv, "voicechat.source.sha256.llm_config", m->sha_llm_cfg);
    ft_gguf_kv_add_string(kv, "voicechat.source.sha256.llm_tokenizer", m->sha_tok);
    if (in_proj_split(m, kv) || token_ids(m, kv) || buffers(m, kv) || vcc_tokenizers(m, kv))
        return -1;
    return kv->failed ? -1 : 0;
}
