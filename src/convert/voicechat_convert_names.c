/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   voicechat_convert_names.c
 * @brief  The VoiceChat converter's GGUF names and storage rule.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "voicechat_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int put(char *dst, size_t cap, const char *a, const char *b)
{
    int n = snprintf(dst, cap, "%s%s", a, b);
    return n < 0 || (size_t)n >= cap || n >= VC_GGUF_NAME_MAX ? -1 : 0;
}

/* stt_model.llm.layers.N.<rest> -> blk.N.<llama.cpp name> */
static int llm_layer(const char *s, char *dst, size_t cap)
{
    static const struct {
        const char *hf, *gg;
    } map[] = {
        {"norm.weight", "attn_norm.weight"},
        {"mixer.in_proj.weight", "ssm_in.weight"},
        {"mixer.conv1d.weight", "ssm_conv1d.weight"},
        {"mixer.conv1d.bias", "ssm_conv1d.bias"},
        {"mixer.dt_bias", "ssm_dt.bias"},
        {"mixer.A_log", "ssm_a_log"},
        {"mixer.D", "ssm_d"},
        {"mixer.norm.weight", "ssm_norm.weight"},
        {"mixer.out_proj.weight", "ssm_out.weight"},
        {"mixer.q_proj.weight", "attn_q.weight"},
        {"mixer.k_proj.weight", "attn_k.weight"},
        {"mixer.v_proj.weight", "attn_v.weight"},
        {"mixer.o_proj.weight", "attn_output.weight"},
        {"mixer.up_proj.weight", "ffn_up.weight"},
        {"mixer.down_proj.weight", "ffn_down.weight"},
    };
    char *end = NULL;
    long n = strtol(s, &end, 10);
    if (end == s || *end != '.' || n < 0 || n > 9999)
        return -1;
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++) {
        if (strcmp(end + 1, map[i].hf) == 0) {
            char num[24];
            snprintf(num, sizeof(num), "blk.%ld.", n);
            return put(dst, cap, num, map[i].gg);
        }
    }
    return -1;
}

int vcc_gguf_name(const char *hf, char *dst, size_t cap)
{
    static const struct {
        const char *hf, *gg;
    } whole[] = {
        {"stt_model.embed_tokens.weight", "token_embd.weight"},
        {"stt_model.lm_head.weight", "output.weight"},
        {"stt_model.function_head.weight", "func_head.weight"},
        {"stt_model.llm.norm_f.weight", "output_norm.weight"},
    };
    static const struct {
        const char *hf, *gg;
    } prefix[] = { /* longest first */
        {"stt_model.perception.preprocessor.featurizer.", "mel."},
        {"stt_model.perception.encoder.", "enc."},
        {"stt_model.perception.proj.", "enc_proj."},
        {"stt_model.rnnt_decoder.prediction.", "rnnt.pred."},
        {"stt_model.rnnt_joint.", "rnnt.joint."},
        {"tts_model.tts_model.embed_subword.backbone.encoder.", "tts.cas."},
        {"tts_model.tts_model.embed_subword.", "tts.subword."},
        {"tts_model.tts_model.", "tts."},
        {"tts_model.audio_codec.", "codec."},
        {"tts_model.", "vc."},
    };
    const char *llm = "stt_model.llm.layers.";
    if (!hf || !dst || !cap)
        return -1;
    for (size_t i = 0; i < sizeof(whole) / sizeof(whole[0]); i++)
        if (strcmp(hf, whole[i].hf) == 0)
            return put(dst, cap, whole[i].gg, "");
    if (strncmp(hf, llm, strlen(llm)) == 0)
        return llm_layer(hf + strlen(llm), dst, cap);
    for (size_t i = 0; i < sizeof(prefix) / sizeof(prefix[0]); i++) {
        size_t n = strlen(prefix[i].hf);
        if (strncmp(hf, prefix[i].hf, n) == 0 && hf[n])
            return put(dst, cap, prefix[i].gg, hf + n);
    }
    return -1;
}

vcc_storage vcc_storage_of(const char *hf, fs_dtype dt)
{
    static const char *const bf16[] = {"stt_model.llm.", "stt_model.embed_tokens.", "stt_model.lm_head.",
                                       "stt_model.function_head.", "stt_model.perception.encoder.",
                                       "stt_model.perception.proj."};
    if (dt == FS_DTYPE_I64)
        return VCC_META_I32;
    for (size_t i = 0; hf && i < sizeof(bf16) / sizeof(bf16[0]); i++)
        if (strncmp(hf, bf16[i], strlen(bf16[i])) == 0)
            return VCC_BF16;
    return VCC_F32;
}
