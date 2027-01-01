/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_voicechat_convert.c
 * @brief  `moltra-convert voicechat` on a synthetic 2-layer checkpoint (tests/voicechat_convert_fixture.inc):
 *         names, dims in GGUF order, BF16 = round-to-nearest-even of the F32 source (ties included), F32
 *         byte-equal, a scalar as one element, the I64 buffers as int32 metadata, the Mamba in_proj split
 *         (z, xBC, dt) and its check against the tensor, token ids, the three tokenizers, the char vocabulary,
 *         provenance, determinism, --metadata-only, and refusals (unknown tensor, wrong in_proj rows).
 *         Red proof: tests/voicechat_convert_mutants.sh.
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

#include "../src/convert/voicechat_convert.h"
#include "../src/convert/voicechat_convert_internal.h"
#include "../src/formats/gguf.h"

#define DIR "build/test_voicechat_convert"
#define OUT DIR "/out.gguf"

static int failures;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                      \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

#include "voicechat_convert_fixture.inc"

static int convert(int metadata_only)
{
    pn_vc_conv_opts o = {DIR "/vc", DIR "/llm", OUT, "nvidia/VoiceChat@rev", "nvidia/Nano@rev", metadata_only};
    return pn_voicechat_convert(&o);
}

/* The test's own bf16 rounding: nearest, ties to even (the fixture has no NaN). */
static uint16_t want_bf16(float v)
{
    uint32_t b;
    memcpy(&b, &v, 4);
    uint32_t hi = b >> 16, lo = b & 0xffff;
    return (uint16_t)(hi + (lo > 0x8000 || (lo == 0x8000 && (hi & 1))));
}

static int dims_are(const pn_gguf_tensor_info *t, uint32_t n, uint64_t a, uint64_t b, uint64_t c)
{
    return t && t->n_dims == n && t->dims[0] == a && (n < 2 || t->dims[1] == b) && (n < 3 || t->dims[2] == c);
}

static int bf16_tensor_ok(pn_gguf_file *g, const char *name, size_t n)
{
    pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, name);
    const uint16_t *d = pn_gguf_tensor_data(g, name);
    if (!t || !d || t->type != GGUF_QUANT_BF16)
        return 0;
    for (size_t i = 0; i < n; i++)
        if (d[i] != want_bf16(fx_vals[i]))
            return 0;
    return 1;
}

static int f32_tensor_ok(pn_gguf_file *g, const char *name, size_t n)
{
    pn_gguf_tensor_info *t = pn_gguf_find_tensor(g, name);
    const float *d = pn_gguf_tensor_data(g, name);
    return t && d && t->type == GGUF_QUANT_F32 && memcmp(d, fx_vals, n * 4) == 0;
}

/* GGUF array strings are length-prefixed, not NUL-terminated. */
static int str_at(pn_gguf_arr *a, uint64_t i, const char *want)
{
    const char *s = pn_gguf_arr_str(a, i);
    uint64_t len = 0;
    if (!s)
        return 0;
    memcpy(&len, s - 8, 8);
    return len == strlen(want) && memcmp(s, want, len) == 0;
}

static int i32_arr_is(pn_gguf_file *g, const char *key, const int32_t *v, uint64_t n)
{
    pn_gguf_arr *a = pn_gguf_get_arr(g, key);
    return a && a->elem_type == GGUF_TYPE_INT32 && a->n == n && memcmp(a->data, v, n * 4) == 0;
}

static void check_output(void)
{
    pn_gguf_file *g = pn_gguf_open(OUT);
    CHECK(g != NULL);
    if (!g)
        return;
    CHECK(g->n_tensors == 27);
    CHECK(strcmp(pn_gguf_get_str(g, "general.architecture"), "voicechat") == 0);
    /* names, dims (GGUF order), storage */
    CHECK(dims_are(pn_gguf_find_tensor(g, "blk.0.ssm_in.weight"), 2, FX_D, 14, 0));
    CHECK(dims_are(pn_gguf_find_tensor(g, "blk.0.ssm_conv1d.weight"), 3, 4, 1, 8));
    CHECK(dims_are(pn_gguf_find_tensor(g, "blk.1.attn_k.weight"), 2, FX_D, 4, 0));
    CHECK(dims_are(pn_gguf_find_tensor(g, "token_embd.weight"), 2, FX_D, FX_VOCAB, 0));
    CHECK(dims_are(pn_gguf_find_tensor(g, "tts.gated_fusion_audio_text.residual_scale"), 1, 1, 0, 0));
    CHECK(dims_are(pn_gguf_find_tensor(g, "vc.audio_prompt_latents.Aria"), 3, 4, 2, 1));
    CHECK(bf16_tensor_ok(g, "blk.0.ssm_in.weight", 14 * FX_D));
    CHECK(bf16_tensor_ok(g, "blk.0.ssm_a_log", 2));
    CHECK(bf16_tensor_ok(g, "output.weight", FX_VOCAB * FX_D));
    CHECK(bf16_tensor_ok(g, "func_head.weight", FX_VOCAB * FX_D));
    CHECK(bf16_tensor_ok(g, "enc.layers.0.norm_out.weight", 3));
    CHECK(bf16_tensor_ok(g, "enc_proj.weight", 3 * FX_D));
    CHECK(f32_tensor_ok(g, "mel.fb", 6));
    CHECK(f32_tensor_ok(g, "rnnt.joint.enc.weight", 6));
    CHECK(f32_tensor_ok(g, "tts.rvq_embs", 12));
    CHECK(f32_tensor_ok(g, "codec.decoder.layers.0.weight", 12));
    CHECK(f32_tensor_ok(g, "tts.gated_fusion_audio_text.residual_scale", 1));
    CHECK(pn_gguf_find_tensor(g, "vc._control_codes") == NULL);
    /* the I64 buffers */
    static const int32_t codes[3] = {1024, 1025, 1026}, silence[2] = {7, 9}, pad[1] = {40};
    CHECK(i32_arr_is(g, "voicechat.buf.vc._control_codes", codes, 3));
    CHECK(i32_arr_is(g, "voicechat.buf.vc.codec_silence_tokens", silence, 2));
    CHECK(i32_arr_is(g, "voicechat.buf.tts.subword.bos_eos_emb.pad_tensor", pad, 1));
    /* LLM structure */
    static const int32_t split[3] = {4, 8, 2};
    CHECK(i32_arr_is(g, "voicechat.llm.ssm.in_proj_split", split, 3));
    CHECK(strcmp(pn_gguf_get_str(g, "voicechat.llm.layer_pattern"), "M*") == 0);
    CHECK(pn_gguf_get_u32(g, "voicechat.llm.ssm.inner_size", 0) == 4);
    CHECK(pn_gguf_get_u32(g, "voicechat.llm.attention.head_count_kv", 0) == 1);
    CHECK(pn_gguf_get_f32(g, "voicechat.fusion.function_weight", 0) == 2.0f);
    CHECK(pn_gguf_get_u32(g, "voicechat.enc.att_context_left", 0) == 70);
    CHECK(pn_gguf_get_f32(g, "voicechat.tts.query_pre_attn_scalar", 0) == 256.0f);
    CHECK(pn_gguf_get_u32(g, "voicechat.codec.samples_per_frame", 0) == 1764);
    /* token ids */
    CHECK(pn_gguf_get_u32(g, "tokenizer.ggml.bos_token_id", 99) == 1);
    CHECK(pn_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", 99) == 2);
    CHECK(pn_gguf_get_u32(g, "tokenizer.ggml.padding_token_id", 99) == 12);
    CHECK(pn_gguf_get_u32(g, "voicechat.token.sotc", 99) == 20);
    CHECK(pn_gguf_get_u32(g, "voicechat.token.eotr", 99) == 22);
    CHECK(pn_gguf_get_u32(g, "voicechat.token.user_bos", 99) == 23);
    CHECK(pn_gguf_get_u32(g, "voicechat.token.user_eos", 99) == 24);
    /* the LLM tokenizer */
    pn_gguf_arr *tok = pn_gguf_get_arr(g, "tokenizer.ggml.tokens");
    pn_gguf_arr *type = pn_gguf_get_arr(g, "tokenizer.ggml.token_type");
    pn_gguf_arr *mg = pn_gguf_get_arr(g, "tokenizer.ggml.merges");
    CHECK(tok && tok->n == FX_VOCAB && str_at(tok, 12, "<SPECIAL_12>"));
    CHECK(tok && str_at(tok, 28, "\xc4\xa0" "a") && str_at(tok, 35, "[PAD35]"));
    CHECK(type && type->n == FX_VOCAB && ((int32_t *)type->data)[1] == 3 && ((int32_t *)type->data)[27] == 1 &&
          ((int32_t *)type->data)[39] == 5);
    CHECK(mg && mg->n == 2 && str_at(mg, 1, "\xc4\xa0 a"));
    CHECK(strcmp(pn_gguf_get_str(g, "tokenizer.ggml.pre"), "tekken") == 0);
    /* the TTS char vocabulary: single code points by id */
    pn_gguf_arr *cv = pn_gguf_get_arr(g, "voicechat.tts.char_vocab");
    static const int32_t cids[6] = {23, 24, 25, 26, 29, 30};
    CHECK(cv && cv->n == 6 && str_at(cv, 4, "\xc3\xa9"));
    CHECK(i32_arr_is(g, "voicechat.tts.char_token_ids", cids, 6));
    /* the RNN-T tokenizer */
    pn_gguf_arr *sp = pn_gguf_get_arr(g, "voicechat.rnnt.tokenizer_model");
    pn_gguf_arr *pieces = pn_gguf_get_arr(g, "voicechat.rnnt.pieces");
    CHECK(sp && sp->elem_type == GGUF_TYPE_UINT8 && sp->n == 26 && memcmp(sp->data, "\x0a\x05<unk>", 7) == 0);
    CHECK(pieces && pieces->n == 3 && str_at(pieces, 1, "\xe2\x96\x81t"));
    /* provenance */
    CHECK(strcmp(pn_gguf_get_str(g, "voicechat.source.repo"), "nvidia/VoiceChat@rev") == 0);
    CHECK(strlen(pn_gguf_get_str(g, "voicechat.source.sha256.model")) == 64);
    pn_gguf_close(g);
}

static char *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    char *b = NULL;
    if (f && fseek(f, 0, SEEK_END) == 0) {
        long len = ftell(f);
        b = len > 0 ? malloc((size_t)len) : NULL;
        if (b && (fseek(f, 0, SEEK_SET) != 0 || fread(b, 1, (size_t)len, f) != (size_t)len)) {
            free(b);
            b = NULL;
        }
        *n = len > 0 ? (size_t)len : 0;
    }
    if (f)
        fclose(f);
    return b;
}

int main(void)
{
    mkdir("build", 0755);
    CHECK(fx_write(NULL, NULL, 14) == 0);
    CHECK(convert(0) == 0);
    check_output();
    /* deterministic */
    size_t n1 = 0, n2 = 0;
    char *a = slurp(OUT, &n1);
    CHECK(convert(0) == 0);
    char *b = slurp(OUT, &n2);
    CHECK(a && b && n1 == n2 && memcmp(a, b, n1) == 0);
    free(a);
    free(b);
    /* --metadata-only: no tensors, the same keys */
    CHECK(convert(1) == 0);
    pn_gguf_file *g = pn_gguf_open(OUT);
    CHECK(g && g->n_tensors == 0 && pn_gguf_get_arr(g, "voicechat.tts.char_vocab") != NULL);
    if (g)
        pn_gguf_close(g);
    /* refusals */
    CHECK(fx_write(NULL, "stt_model.something_new.weight", 14) == 0 && convert(0) != 0);
    CHECK(fx_write(NULL, NULL, 13) == 0 && convert(0) != 0);
    CHECK(fx_write("tts_model.tts_model.embed_subword.embed_tokens.weight", NULL, 14) == 0 && convert(0) == 0);
    if (failures) {
        fprintf(stderr, "test_voicechat_convert: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_voicechat_convert: ok\n");
    return 0;
}
