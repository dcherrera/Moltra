/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_qwen3tts_model.c
 * @brief  Qwen3-TTS end to end on a tiny random checkpoint written under build/: convert (moltra-convert's
 *         path), pn_load (the talker on the dense Qwen3 path + the attachment), the speech capability, greedy and
 *         seeded generation (frames in range, repeatable), a speaker x-vector row, the codec decode. A wiring
 *         test: it proves the names, shapes and loops fit, not the numbers (that is G1a on the real model).
 * @status None
 * @issues None
 * @todo   None
 */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "safetensors/safetensors.h"

#include "../include/moltra.h"
#include "../src/convert/qwen3tts_convert.h"
#include "../src/core/engine.h"
#include "../src/core/load_guard.h"
#include "../src/models/qwen3tts_model.h"
#include "../src/models/qwen3tts_talker.h"

#define DIR "build/test_qwen3tts_model"
#define CHECK(c, ...)                                                                                            \
    do {                                                                                                         \
        if (!(c)) {                                                                                              \
            fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__);                                               \
            fprintf(stderr, __VA_ARGS__);                                                                        \
            fprintf(stderr, "\n");                                                                               \
            failures++;                                                                                          \
        }                                                                                                        \
    } while (0)

enum { D = 32, H = 4, KV = 2, HD = 8, FF = 64, CV = 3072, TV = 35, CD = 32, CVOC = 2048, SC = 16, NM = 8 };

static int failures;
static uint64_t seed = 3;

static float rnd(float scale)
{
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return scale * ((float)(seed >> 40) / 16777216.0f * 2.0f - 1.0f);
}

/* Add a tensor of random values (BF16 for the model file, F32 for the codec). dims outermost first. */
static void add(fs_writer *w, int bf16, float scale, const char *name, int nd, int64_t a, int64_t b, int64_t c)
{
    int64_t shape[3] = { a, b, c };
    size_t n = (size_t)a * (nd > 1 ? (size_t)b : 1) * (nd > 2 ? (size_t)c : 1);
    if (bf16) {
        uint16_t *v = malloc(n * 2);
        for (size_t i = 0; i < n; i++) {
            float f = rnd(scale);
            uint32_t bits;
            memcpy(&bits, &f, 4);
            v[i] = (uint16_t)(bits >> 16);
        }
        fs_writer_add_tensor(w, name, FS_DTYPE_BF16, shape, nd, v);
        free(v);
    } else {
        float *v = malloc(n * 4);
        for (size_t i = 0; i < n; i++)
            v[i] = rnd(scale);
        fs_writer_add_tensor(w, name, FS_DTYPE_F32, shape, nd, v);
        free(v);
    }
}

static void addf(fs_writer *w, int bf16, float scale, int nd, int64_t a, int64_t b, int64_t c, const char *fmt, ...)
    __attribute__((format(printf, 8, 9)));
static void addf(fs_writer *w, int bf16, float scale, int nd, int64_t a, int64_t b, int64_t c, const char *fmt, ...)
{
    char name[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    add(w, bf16, scale, name, nd, a, b, c);
}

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

static void write_json(void)
{
    put("config.json",
        "{\"tts_bos_token_id\":33,\"tts_eos_token_id\":34,\"tts_pad_token_id\":32,"
        "\"speaker_encoder_config\":{\"enc_dim\":32,\"sample_rate\":24000},"
        "\"talker_config\":{\"num_hidden_layers\":1,\"hidden_size\":32,\"num_attention_heads\":4,"
        "\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":64,\"vocab_size\":3072,"
        "\"max_position_embeddings\":4096,\"num_code_groups\":16,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000,"
        "\"codec_pad_id\":2148,\"codec_bos_id\":2149,\"codec_eos_token_id\":2150,\"codec_think_id\":2154,"
        "\"codec_nothink_id\":2155,\"codec_think_bos_id\":2156,\"codec_think_eos_id\":2157,"
        "\"text_vocab_size\":35,\"text_hidden_size\":32,\"codec_language_id\":{\"english\":2050},"
        "\"code_predictor_config\":{\"num_hidden_layers\":1,\"hidden_size\":32,\"num_attention_heads\":4,"
        "\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":64,\"vocab_size\":2048,"
        "\"max_position_embeddings\":64,\"num_code_groups\":16,\"rms_norm_eps\":1e-06,\"rope_theta\":1000000}}}");
    put("generation_config.json", "{\"temperature\":0.9,\"top_k\":50,\"top_p\":1.0,\"repetition_penalty\":1.05,"
                                  "\"subtalker_temperature\":0.9,\"subtalker_top_k\":50,\"subtalker_top_p\":1.0,"
                                  "\"max_new_tokens\":64}");
    put("speech_tokenizer/config.json",
        "{\"decoder_config\":{\"codebook_size\":2048,\"codebook_dim\":4,\"latent_dim\":4,\"hidden_size\":4,"
        "\"num_attention_heads\":1,\"head_dim\":4,\"num_hidden_layers\":1,\"intermediate_size\":8,"
        "\"sliding_window\":72,\"decoder_dim\":16,\"num_quantizers\":16,\"rope_theta\":10000,"
        "\"rms_norm_eps\":1e-05,\"upsample_rates\":[2,2,2,2],\"upsampling_ratios\":[2,2]}}");
    char vocab[1024] = "{";
    for (int i = 0; i < 26; i++)
        snprintf(vocab + strlen(vocab), sizeof(vocab) - strlen(vocab), "\"%c\":%d,", 'a' + i, i);
    strcat(vocab, "\"\xc4\x8a\":26,\"\xc4\xa0\":27,\"assistant\":28}");
    put("vocab.json", vocab);
    put("merges.txt", "#version: 0.2\n");
    put("tokenizer_config.json",
        "{\"eos_token\":\"<|im_end|>\",\"pad_token\":\"<|endoftext|>\",\"added_tokens_decoder\":{"
        "\"29\":{\"content\":\"<|endoftext|>\",\"special\":true},"
        "\"30\":{\"content\":\"<|im_start|>\",\"special\":true},"
        "\"31\":{\"content\":\"<|im_end|>\",\"special\":true},\"32\":{\"content\":\"<tts_pad>\",\"special\":true},"
        "\"33\":{\"content\":\"<tts_text_bos>\",\"special\":true},"
        "\"34\":{\"content\":\"<tts_text_eod>\",\"special\":true}}}");
}

static void write_model(void)
{
    fs_writer *w = fs_writer_new();
    const char *L = "talker.model.layers.0.";
    char n[128];
#define T(name, nd, a, b, c) (snprintf(n, sizeof(n), "%s%s", L, name), add(w, 1, 0.3f, n, nd, a, b, c))
    T("input_layernorm.weight", 1, D, 0, 0);
    T("post_attention_layernorm.weight", 1, D, 0, 0);
    T("self_attn.q_proj.weight", 2, H * HD, D, 0);
    T("self_attn.k_proj.weight", 2, KV * HD, D, 0);
    T("self_attn.v_proj.weight", 2, KV * HD, D, 0);
    T("self_attn.o_proj.weight", 2, D, H * HD, 0);
    T("self_attn.q_norm.weight", 1, HD, 0, 0);
    T("self_attn.k_norm.weight", 1, HD, 0, 0);
    T("mlp.gate_proj.weight", 2, FF, D, 0);
    T("mlp.up_proj.weight", 2, FF, D, 0);
    T("mlp.down_proj.weight", 2, D, FF, 0);
#undef T
    add(w, 1, 1.0f, "talker.model.norm.weight", 1, D, 0, 0);
    add(w, 1, 0.5f, "talker.model.codec_embedding.weight", 2, CV, D, 0);
    add(w, 1, 0.5f, "talker.codec_head.weight", 2, CV, D, 0);
    add(w, 1, 0.5f, "talker.model.text_embedding.weight", 2, TV, D, 0);
    add(w, 1, 0.3f, "talker.text_projection.linear_fc1.weight", 2, D, D, 0);
    add(w, 1, 0.1f, "talker.text_projection.linear_fc1.bias", 1, D, 0, 0);
    add(w, 1, 0.3f, "talker.text_projection.linear_fc2.weight", 2, D, D, 0);
    add(w, 1, 0.1f, "talker.text_projection.linear_fc2.bias", 1, D, 0, 0);
    const char *P = "talker.code_predictor.";
#define C(nd, a, b, ...) addf(w, 1, 0.3f, nd, a, b, 0, __VA_ARGS__)
    C(1, CD, 0, "%smodel.layers.0.input_layernorm.weight", P);
    C(1, CD, 0, "%smodel.layers.0.post_attention_layernorm.weight", P);
    C(2, H * HD, CD, "%smodel.layers.0.self_attn.q_proj.weight", P);
    C(2, KV * HD, CD, "%smodel.layers.0.self_attn.k_proj.weight", P);
    C(2, KV * HD, CD, "%smodel.layers.0.self_attn.v_proj.weight", P);
    C(2, CD, H * HD, "%smodel.layers.0.self_attn.o_proj.weight", P);
    C(1, HD, 0, "%smodel.layers.0.self_attn.q_norm.weight", P);
    C(1, HD, 0, "%smodel.layers.0.self_attn.k_norm.weight", P);
    C(2, FF, CD, "%smodel.layers.0.mlp.gate_proj.weight", P);
    C(2, FF, CD, "%smodel.layers.0.mlp.up_proj.weight", P);
    C(2, CD, FF, "%smodel.layers.0.mlp.down_proj.weight", P);
    C(1, CD, 0, "%smodel.norm.weight", P);
    C(2, CD, D, "%ssmall_to_mtp_projection.weight", P);
    C(1, CD, 0, "%ssmall_to_mtp_projection.bias", P);
    for (int k = 0; k < 15; k++) {
        C(2, CVOC, CD, "%slm_head.%d.weight", P, k);
        C(2, CVOC, D, "%smodel.codec_embedding.%d.weight", P, k);
    }
#undef C
#define S(nd, a, b, c, ...) addf(w, 1, 0.3f, nd, a, b, c, __VA_ARGS__)
    S(3, SC, NM, 5, "speaker_encoder.blocks.0.conv.weight");
    S(1, SC, 0, 0, "speaker_encoder.blocks.0.conv.bias");
    for (int b = 1; b <= 3; b++) {
        S(3, SC, SC, 1, "speaker_encoder.blocks.%d.tdnn1.conv.weight", b);
        S(1, SC, 0, 0, "speaker_encoder.blocks.%d.tdnn1.conv.bias", b);
        S(3, SC, SC, 1, "speaker_encoder.blocks.%d.tdnn2.conv.weight", b);
        S(1, SC, 0, 0, "speaker_encoder.blocks.%d.tdnn2.conv.bias", b);
        for (int i = 0; i < 7; i++) {
            S(3, SC / 8, SC / 8, 3, "speaker_encoder.blocks.%d.res2net_block.blocks.%d.conv.weight", b, i);
            S(1, SC / 8, 0, 0, "speaker_encoder.blocks.%d.res2net_block.blocks.%d.conv.bias", b, i);
        }
        S(3, 4, SC, 1, "speaker_encoder.blocks.%d.se_block.conv1.weight", b);
        S(1, 4, 0, 0, "speaker_encoder.blocks.%d.se_block.conv1.bias", b);
        S(3, SC, 4, 1, "speaker_encoder.blocks.%d.se_block.conv2.weight", b);
        S(1, SC, 0, 0, "speaker_encoder.blocks.%d.se_block.conv2.bias", b);
    }
    S(3, 3 * SC, 3 * SC, 1, "speaker_encoder.mfa.conv.weight");
    S(1, 3 * SC, 0, 0, "speaker_encoder.mfa.conv.bias");
    S(3, 4, 9 * SC, 1, "speaker_encoder.asp.tdnn.conv.weight");
    S(1, 4, 0, 0, "speaker_encoder.asp.tdnn.conv.bias");
    S(3, 3 * SC, 4, 1, "speaker_encoder.asp.conv.weight");
    S(1, 3 * SC, 0, 0, "speaker_encoder.asp.conv.bias");
    S(3, D, 6 * SC, 1, "speaker_encoder.fc.weight");
    S(1, D, 0, 0, "speaker_encoder.fc.bias");
#undef S
    fs_writer_save(w, DIR "/model.safetensors");
    fs_writer_free(w);
}

static void write_codec(void)
{
    fs_writer *w = fs_writer_new();
#define K(nd, a, b, c, ...) addf(w, 0, 0.3f, nd, a, b, c, "decoder." __VA_ARGS__)
    for (int q = 0; q < 16; q++) {
        const char *g = q == 0 ? "rvq_first" : "rvq_rest";
        int l = q == 0 ? 0 : q - 1;
        K(2, 2048, 2, 0, "quantizer.%s.vq.layers.%d._codebook.embedding_sum", g, l);
        char un[128];
        static float ones[2048];
        int64_t us[1] = { 2048 };
        for (int i = 0; i < 2048; i++)
            ones[i] = 1.0f;
        snprintf(un, sizeof(un), "decoder.quantizer.%s.vq.layers.%d._codebook.cluster_usage", g, l);
        fs_writer_add_tensor(w, un, FS_DTYPE_F32, us, 1, ones);
    }
    K(3, 4, 2, 1, "quantizer.rvq_first.output_proj.weight");
    K(3, 4, 2, 1, "quantizer.rvq_rest.output_proj.weight");
    K(3, 4, 4, 3, "pre_conv.conv.weight");
    K(1, 4, 0, 0, "pre_conv.conv.bias");
    K(2, 4, 4, 0, "pre_transformer.input_proj.weight");
    K(1, 4, 0, 0, "pre_transformer.input_proj.bias");
    K(2, 4, 4, 0, "pre_transformer.output_proj.weight");
    K(1, 4, 0, 0, "pre_transformer.output_proj.bias");
    K(1, 4, 0, 0, "pre_transformer.norm.weight");
    static const char *const lw[] = { "input_layernorm.weight", "post_attention_layernorm.weight",
                                      "self_attn_layer_scale.scale", "mlp_layer_scale.scale" };
    for (int i = 0; i < 4; i++)
        K(1, 4, 0, 0, "pre_transformer.layers.0.%s", lw[i]);
    static const char *const sq[] = { "q_proj", "k_proj", "v_proj", "o_proj" };
    for (int i = 0; i < 4; i++)
        K(2, 4, 4, 0, "pre_transformer.layers.0.self_attn.%s.weight", sq[i]);
    K(2, 8, 4, 0, "pre_transformer.layers.0.mlp.gate_proj.weight");
    K(2, 8, 4, 0, "pre_transformer.layers.0.mlp.up_proj.weight");
    K(2, 4, 8, 0, "pre_transformer.layers.0.mlp.down_proj.weight");
    for (int u = 0; u < 2; u++) {
        K(3, 4, 4, 2, "upsample.%d.0.conv.weight", u);
        K(1, 4, 0, 0, "upsample.%d.0.conv.bias", u);
        K(3, 4, 1, 7, "upsample.%d.1.dwconv.conv.weight", u);
        K(1, 4, 0, 0, "upsample.%d.1.dwconv.conv.bias", u);
        K(1, 4, 0, 0, "upsample.%d.1.norm.weight", u);
        K(1, 4, 0, 0, "upsample.%d.1.norm.bias", u);
        K(2, 16, 4, 0, "upsample.%d.1.pwconv1.weight", u);
        K(1, 16, 0, 0, "upsample.%d.1.pwconv1.bias", u);
        K(2, 4, 16, 0, "upsample.%d.1.pwconv2.weight", u);
        K(1, 4, 0, 0, "upsample.%d.1.pwconv2.bias", u);
        K(1, 4, 0, 0, "upsample.%d.1.gamma", u);
    }
    K(3, 16, 4, 7, "decoder.0.conv.weight");
    K(1, 16, 0, 0, "decoder.0.conv.bias");
    for (int i = 1, c = 16; i <= 4; i++, c /= 2) {
        K(1, c, 0, 0, "decoder.%d.block.0.alpha", i);
        K(1, c, 0, 0, "decoder.%d.block.0.beta", i);
        K(3, c, c / 2, 4, "decoder.%d.block.1.conv.weight", i);
        K(1, c / 2, 0, 0, "decoder.%d.block.1.conv.bias", i);
        for (int u = 2; u <= 4; u++) {
            K(1, c / 2, 0, 0, "decoder.%d.block.%d.act1.alpha", i, u);
            K(1, c / 2, 0, 0, "decoder.%d.block.%d.act1.beta", i, u);
            K(1, c / 2, 0, 0, "decoder.%d.block.%d.act2.alpha", i, u);
            K(1, c / 2, 0, 0, "decoder.%d.block.%d.act2.beta", i, u);
            K(3, c / 2, c / 2, 7, "decoder.%d.block.%d.conv1.conv.weight", i, u);
            K(1, c / 2, 0, 0, "decoder.%d.block.%d.conv1.conv.bias", i, u);
            K(3, c / 2, c / 2, 1, "decoder.%d.block.%d.conv2.conv.weight", i, u);
            K(1, c / 2, 0, 0, "decoder.%d.block.%d.conv2.conv.bias", i, u);
        }
    }
    K(1, 1, 0, 0, "decoder.5.alpha");
    K(1, 1, 0, 0, "decoder.5.beta");
    K(3, 1, 1, 7, "decoder.6.conv.weight");
    K(1, 1, 0, 0, "decoder.6.conv.bias");
#undef K
    fs_writer_save(w, DIR "/speech_tokenizer/model.safetensors");
    fs_writer_free(w);
}

typedef struct {
    int steps, last_null, n, cp_steps;
    int picks[3][16];
    float l0[4096], l1[4096];
} trace_t;

static void on_step(void *user, int frame, int k, const float *logits, int n_vocab, int picked)
{
    trace_t *t = user;
    if (frame < 3)
        t->picks[frame][k] = picked;
    if (k > 0) {
        t->cp_steps++;
        return;
    }
    if (n_vocab <= 4096 && frame < 2)
        memcpy(frame ? t->l1 : t->l0, logits, sizeof(float) * (size_t)n_vocab);
    t->n = n_vocab;
    t->steps++;
    t->last_null = picked == -1;
}

/* A forced run of 3 frames; codes = our picks under the forcing. */
static int forced_run(pn_model *m, const int *force, int *codes, trace_t *t, char *err, size_t cap)
{
    int *c = NULL, f = 0;
    memset(t, 0, sizeof(*t));
    pn_q3tts_gen_opts o = { .text = "hello", .lang = "english", .max_frames = 4, .greedy = 1, .force_codes = force,
                            .n_force_frames = 3, .on_step = on_step, .step_user = t };
    int rc = pn_q3tts_generate(m, &o, &c, &f, err, cap);
    if (rc == 0 && f == 3)
        memcpy(codes, c, sizeof(int) * 16 * 3);
    free(c);
    return rc == 0 && f == 3 ? 0 : -1;
}

static int codes_ok(const int *codes, int frames)
{
    for (int i = 0; i < frames * 16; i++)
        if (codes[i] < 0 || codes[i] >= CVOC)
            return 0;
    return 1;
}

int main(void)
{
    char err[256] = "";
    mkdir("build", 0755);
    mkdir(DIR, 0755);
    mkdir(DIR "/speech_tokenizer", 0755);
    write_json();
    write_model();
    write_codec();
    pn_q3tts_conv_opts co = { .model_dir = DIR, .out = DIR "/tiny.gguf" };
    CHECK(pn_qwen3tts_convert(&co) == 0, "convert");
    pn_model *m = pn_load(DIR "/tiny.gguf");
    CHECK(m != NULL, "pn_load: %s", pn_load_refusal_last());
    if (!m)
        return 1;
    CHECK(m->tts != NULL && m->config.arch == PN_ARCH_QWEN3, "attached, talker runs as qwen3");
    CHECK(pn_model_caps(m) == PN_CAP_SPEECH, "speech capability (%u)", pn_model_caps(m));
    const int max_frames = ((pn_q3tts_model *)m->tts)->max_frames;
    CHECK(max_frames > 0 && m->config.ctx_cap == Q3T_PROMPT_ROWS + max_frames,
          "KV ring %d = %d prompt rows + %d frames, not the session default", m->config.ctx_cap, Q3T_PROMPT_ROWS,
          max_frames);

    int *a = NULL, *b = NULL, fa = 0, fb = 0;
    pn_q3tts_gen_opts big = { .text = "hello", .lang = "english", .max_frames = m->config.ctx_cap, .greedy = 1 };
    CHECK(pn_q3tts_generate(m, &big, &a, &fa, err, sizeof(err)) != 0 && !a && strstr(err, "KV ring"),
          "more frames than the ring holds is refused: %s", err);
    pn_q3tts_gen_opts o = { .text = "hello", .lang = "english", .max_frames = 4, .greedy = 1 };
    CHECK(pn_q3tts_generate(m, &o, &a, &fa, err, sizeof(err)) == 0, "greedy generate: %s", err);
    CHECK(fa >= 1 && fa <= 4 && a && codes_ok(a, fa), "greedy frames %d in range", fa);
    CHECK(pn_q3tts_generate(m, &o, &b, &fb, err, sizeof(err)) == 0 && fa == fb &&
              memcmp(a, b, sizeof(int) * 16 * (size_t)fa) == 0,
          "greedy repeats");

    /* Teacher forcing: F2 differs from F1 only in frame 0's codebook 15 (never a code predictor input), F3 only in
     * its codebook 1. */
    static trace_t t1, t2, t3;
    int f1[48], f2[48], f3[48], p1[48], p2[48], p3[48];
    for (int i = 0; i < 48; i++)
        f1[i] = f2[i] = f3[i] = (i * 5 + 1) % CVOC;
    f2[15] = (f1[15] + 7) % CVOC;
    f3[1] = (f1[1] + 7) % CVOC;
    CHECK(forced_run(m, f1, p1, &t1, err, sizeof(err)) == 0 && forced_run(m, f2, p2, &t2, err, sizeof(err)) == 0 &&
              forced_run(m, f3, p3, &t3, err, sizeof(err)) == 0,
          "forced runs: %s", err);
    CHECK(t1.steps == 4 && t1.last_null, "trace: 3 forced frames + the closing step (%d steps)", t1.steps);
    CHECK(t1.cp_steps == 3 * 15 && memcmp(t1.picks, p1, sizeof(t1.picks)) == 0,
          "every code predictor step reported, with the picks returned (%d steps)", t1.cp_steps);
    CHECK(p1[0] == a[0] && memcmp(t1.l0, t2.l0, sizeof(float) * (size_t)t1.n) == 0,
          "step 0 is the prompt's: same logits, the free run's pick");
    CHECK(memcmp(t1.l1, t2.l1, sizeof(float) * (size_t)t1.n) != 0, "the forced frame 0 is what step 1 reads");
    int masked = 0;
    for (int i = 0; i < t1.n; i++)
        masked += t1.l0[i] < -1e29f;
    CHECK(t1.n > CVOC && masked == 0, "the talker logits reach on_step unmasked (%d of %d masked)", masked, t1.n);
    int cp_moved = 0;
    for (int k = 2; k < 16; k++)
        cp_moved |= p1[k] != p3[k];
    CHECK(p1[1] == p3[1] && cp_moved, "the code predictor reads the forced codes, not its picks");
    int bad_force[48] = { CVOC };
    int *x0 = NULL, fx = 0;
    pn_q3tts_gen_opts bo = { .text = "hello", .lang = "english", .max_frames = 4, .greedy = 1, .force_codes = bad_force,
                             .n_force_frames = 3 };
    CHECK(pn_q3tts_generate(m, &bo, &x0, &fx, err, sizeof(err)) != 0 && strstr(err, "codebook entry"),
          "a forced code outside the codebook is refused: %s", err);

    pn_q3tts_gen_opts ns = { .text = "hello", .lang = "english", .max_frames = 4, .greedy = 1, .non_streaming = 1,
                             .repetition_penalty = 1.0f };
    int *nb = NULL, fn = 0;
    CHECK(pn_q3tts_generate(m, &ns, &nb, &fn, err, sizeof(err)) == 0 && fn >= 1 && codes_ok(nb, fn),
          "non-streaming prompt, penalty 1.0: %s", err);
    free(nb);
    free(b);
    b = NULL;

    pn_q3tts_gen_opts s = { .text = "hello", .lang = NULL, .max_frames = 4, .seed = 7 };
    int *c = NULL, *e = NULL, fc = 0, fe = 0;
    CHECK(pn_q3tts_generate(m, &s, &c, &fc, err, sizeof(err)) == 0 &&
              pn_q3tts_generate(m, &s, &e, &fe, err, sizeof(err)) == 0 && fc == fe && fc >= 1 &&
              memcmp(c, e, sizeof(int) * 16 * (size_t)fc) == 0,
          "same seed, same codes (auto language)");

    pn_q3tts_model *tm = m->tts;
    float mel[NM * 20], xv[D];
    for (int i = 0; i < NM * 20; i++)
        mel[i] = rnd(1.0f);
    CHECK(pn_q3tts_spk_embed(tm->ops, &tm->spk, mel, 20, xv) == 0, "x-vector");
    /* seeded draws: a small logit shift from the speaker row moves some draw; an ignored row moves none */
    pn_q3tts_gen_opts x = { .text = "hello", .lang = "english", .xvec = xv, .max_frames = 3, .seed = 11 };
    CHECK(pn_q3tts_generate(m, &x, &b, &fb, err, sizeof(err)) == 0 && fb >= 1, "generate with a speaker row: %s",
          err);
    float xv2[D];   /* a different voice: the speaker row's content must reach the talker */
    for (int i = 0; i < D; i++)
        xv2[i] = -3.0f * xv[i] + 1.0f;
    int *b2 = NULL, fb2 = 0;
    x.xvec = xv2;
    CHECK(pn_q3tts_generate(m, &x, &b2, &fb2, err, sizeof(err)) == 0 && fb2 >= 1, "second voice: %s", err);
    int differs = fb2 != fb || memcmp(b, b2, sizeof(int) * 16 * (size_t)(fb < fb2 ? fb : fb2)) != 0;
    CHECK(differs, "two x-vectors give different codes");
    free(b2);

    const int up = pn_q3tts_codec_upsample(&tm->codec);
    float *pcm = calloc((size_t)fa * up, sizeof(float));
    CHECK(pn_q3tts_codec_decode(tm->ops, &tm->codec, a, fa, pcm) == 0, "codec decode %d frames x %d", fa, up);
    float peak = 0.0f;
    for (int i = 0; i < fa * up; i++)
        peak = fabsf(pcm[i]) > peak ? fabsf(pcm[i]) : peak;
    CHECK(peak > 0.0f && peak <= 1.0f, "audio peak %.3g", peak);
    free(pcm);
    free(a);
    free(b);
    free(c);
    free(e);
    pn_model_free(m);
    if (failures) {
        fprintf(stderr, "test_qwen3tts_model: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_qwen3tts_model: all checks passed\n");
    return 0;
}
