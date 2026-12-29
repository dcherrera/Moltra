/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert_checks.inc
 * @brief  The checks of test_acestep_convert.c: each GGUF read back and compared with its source, then the
 *         converter's refusals.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */

static int dims_are(const pn_gguf_tensor_info *t, uint32_t n, uint64_t d0, uint64_t d1, uint64_t d2)
{
    return t && t->n_dims == n && t->dims[0] == d0 && (n < 2 || t->dims[1] == d1) && (n < 3 || t->dims[2] == d2);
}

/* Array string idx equals `want` (GGUF array strings are length-prefixed, not NUL-terminated). */
static int arr_str_is(pn_gguf_arr *a, uint64_t idx, const char *want, size_t want_len)
{
    const char *s = pn_gguf_arr_str(a, idx);
    uint64_t len = 0;
    if (!s)
        return 0;
    memcpy(&len, s - 8, 8);
    return len == want_len && (!want || memcmp(s, want, want_len) == 0);
}

/* GGUF tensor `gname` holds the same bytes as source tensor `sname` of `st`. */
static int same_bytes(pn_gguf_file *g, const char *gname, fs_file *st, const char *sname)
{
    fs_tensor_info *info = fs_get_info(st, sname);
    const void *a = pn_gguf_tensor_data(g, gname), *b = fs_get_data(st, sname);
    int ok = info && a && b && memcmp(a, b, info->data_size) == 0;
    fs_free_info(info);
    return ok;
}

static void check_dit(void)
{
    pn_gguf_file *g = pn_gguf_open(OUT "/acestep-v15-turbo.gguf");
    fs_file *st = fs_open(HF "/acestep-v15-turbo/model.safetensors");
    CHECK(g && st, "dit gguf + source open");
    if (!g || !st)
        return;
    const char *arch = pn_gguf_get_str(g, "general.architecture");
    CHECK(arch && strcmp(arch, "acestep-dit") == 0, "dit arch");
    CHECK(g->n_tensors == 4, "dit tensors %llu", (unsigned long long)g->n_tensors);
    pn_gguf_tensor_info *pi = pn_gguf_find_tensor(g, "decoder.proj_in.1.weight");
    CHECK(dims_are(pi, 3, 2, 3, 4) && pi->type == GGUF_QUANT_BF16, "proj_in dims reversed, BF16");
    CHECK(same_bytes(g, "decoder.proj_in.1.weight", st, "decoder.proj_in.1.weight"), "proj_in bytes");
    CHECK(same_bytes(g, "encoder.text_projector.weight", st, "encoder.text_projector.weight"), "projector bytes");
    pn_gguf_tensor_info *si = pn_gguf_find_tensor(g, "silence_latent");
    const float *sil = pn_gguf_tensor_data(g, "silence_latent");
    CHECK(dims_are(si, 2, 64, 15000, 0) && si->type == GGUF_QUANT_F32 && sil, "silence dims [15000, 64] F32");
    int tr_ok = sil != NULL;
    for (size_t t = 0; sil && t < 15000; t += 1499)
        for (size_t c = 0; c < 64; c += 7)
            tr_ok &= memcmp(&sil[t * 64 + c], &silence_src[c * 15000 + t], 4) == 0;
    CHECK(tr_ok, "silence transposed to time-major");
    CHECK(pn_gguf_get_u32(g, "acestep.hidden_size", 0) == 4 && pn_gguf_get_u32(g, "acestep.patch_size", 0) == 2,
          "dit hparams");
    CHECK(fabsf(pn_gguf_get_f32(g, "acestep.rope_theta", 0) - 1e6f) < 1.0f, "rope_theta");
    pn_gguf_arr *sl = pn_gguf_get_arr(g, "acestep.sliding_layers");
    CHECK(sl && sl->n == 2 && ((int32_t *)sl->data)[0] == 1 && ((int32_t *)sl->data)[1] == 0, "sliding layers");
    pn_gguf_arr *lv = pn_gguf_get_arr(g, "acestep.fsq_input_levels");
    CHECK(lv && lv->n == 6 && ((int32_t *)lv->data)[3] == 5, "fsq levels");
    pn_gguf_arr *sha = pn_gguf_get_arr(g, "moltra.source.sha256");
    CHECK(sha && sha->n == 3 && arr_str_is(sha, 0, NULL, 64) && arr_str_is(sha, 2, NULL, 64), "dit provenance");
    fs_close(st);
    pn_gguf_close(g);
}

static void check_vae(void)
{
    pn_gguf_file *g = pn_gguf_open(OUT "/oobleck-vae.gguf");
    fs_file *st = fs_open(HF "/vae/diffusion_pytorch_model.safetensors");
    CHECK(g && st, "vae gguf + source open");
    if (!g || !st)
        return;
    CHECK(g->n_tensors == 3, "vae tensors %llu", (unsigned long long)g->n_tensors);
    CHECK(!pn_gguf_find_tensor(g, "decoder.conv1.weight_g") && !pn_gguf_find_tensor(g, "decoder.conv1.weight_v"),
          "weight-norm halves folded away");
    pn_gguf_tensor_info *wi = pn_gguf_find_tensor(g, "decoder.conv1.weight");
    const float *w = pn_gguf_tensor_data(g, "decoder.conv1.weight");
    CHECK(dims_are(wi, 3, 2, 3, 2) && wi->type == GGUF_QUANT_F32 && w, "folded conv dims, F32");
    const uint16_t *gv = fs_get_data(st, "decoder.conv1.weight_g"), *vv = fs_get_data(st, "decoder.conv1.weight_v");
    int fold_ok = w && gv && vv;
    for (int r = 0; fold_ok && r < 2; r++) {
        double ss = 0;
        for (int k = 0; k < 6; k++)
            ss += (double)f32_of(vv[r * 6 + k]) * f32_of(vv[r * 6 + k]);
        for (int k = 0; k < 6; k++)
            fold_ok &= w[r * 6 + k] == (float)((double)f32_of(gv[r]) / sqrt(ss) * f32_of(vv[r * 6 + k]));
    }
    CHECK(fold_ok, "fold = g * v / ||v|| per row (dim 0)");
    CHECK(same_bytes(g, "decoder.conv1.bias", st, "decoder.conv1.bias") &&
              same_bytes(g, "decoder.snake1.alpha", st, "decoder.snake1.alpha"), "bias + snake BF16 as stored");
    CHECK(pn_gguf_get_u32(g, "oobleck.hop_length", 0) == 1920, "hop length");
    fs_close(st);
    pn_gguf_close(g);
}

static void check_qwen3(const char *file, const char *sub)
{
    char gp[256], sp[256];
    snprintf(gp, sizeof(gp), OUT "/%s", file);
    snprintf(sp, sizeof(sp), HF "/%s/model.safetensors", sub);
    pn_gguf_file *g = pn_gguf_open(gp);
    fs_file *st = fs_open(sp);
    CHECK(g && st, "%s open", file);
    if (!g || !st)
        return;
    const char *arch = pn_gguf_get_str(g, "general.architecture");
    CHECK(arch && strcmp(arch, "qwen3") == 0, "%s arch", file);
    CHECK(g->n_tensors == 4 && !pn_gguf_find_tensor(g, "output.weight"), "%s tied, 4 tensors", file);
    CHECK(dims_are(pn_gguf_find_tensor(g, "token_embd.weight"), 2, 4, 24, 0) &&
              same_bytes(g, "token_embd.weight", st, "embed_tokens.weight"), "%s embedding", file);
    CHECK(dims_are(pn_gguf_find_tensor(g, "blk.0.ffn_down.weight"), 2, 6, 4, 0) &&
              same_bytes(g, "blk.0.ffn_down.weight", st, "layers.0.mlp.down_proj.weight"), "%s ffn_down", file);
    CHECK(same_bytes(g, "blk.0.attn_q.weight", st, "layers.0.self_attn.q_proj.weight") &&
              same_bytes(g, "output_norm.weight", st, "norm.weight"), "%s attn_q + norm", file);
    CHECK(pn_gguf_get_u32(g, "qwen3.block_count", 0) == 1 && pn_gguf_get_u32(g, "qwen3.attention.key_length", 0) == 2,
          "%s hparams", file);
    pn_gguf_arr *tok = pn_gguf_get_arr(g, "tokenizer.ggml.tokens");
    CHECK(tok && tok->n == 24 && arr_str_is(tok, 23, "<|audio_code_0|>", 16), "%s tokenizer", file);
    CHECK(!pn_gguf_find_kv(g, "qwen3.pooling_type"), "%s writes no pooling type", file);
    fs_close(st);
    pn_gguf_close(g);
}

static void test_full_conversion(void)
{
    pn_acestep_conv_opts o = {HF, OUT, "test/repo@0", 0};
    CHECK(pn_acestep_convert(&o) == 0, "convert all four");
    check_dit();
    check_vae();
    check_qwen3("acestep-5Hz-lm-1.7B.gguf", "acestep-5Hz-lm-1.7B");
    check_qwen3("qwen3-embedding-0.6B.gguf", "Qwen3-Embedding-0.6B");
}

static void test_refusals(void)
{
    pn_acestep_conv_opts o = {HF, OUT, NULL, PN_ACESTEP_DIT};
    rename(HF "/acestep-v15-turbo/silence_latent.pt", HF "/acestep-v15-turbo/silence.bak");
    CHECK(pn_acestep_convert(&o) != 0, "no silence latent refused");
    rename(HF "/acestep-v15-turbo/silence.bak", HF "/acestep-v15-turbo/silence_latent.pt");
    const char *dn[2] = {"decoder.proj_in.1.weight", "null_condition_emb"};
    const int64_t ds[2][3] = {{4, 3, 2}, {1, 1, 4}};
    const int dd[2] = {3, 3}, f16[2] = {0, 2};   /* F16: same bytes as BF16, so only the dtype check refuses it */
    write_st("acestep-v15-turbo/model.safetensors", dn, ds, dd, f16, 2);
    CHECK(pn_acestep_convert(&o) != 0, "F16 DiT tensor refused");
    char cfg[512];
    snprintf(cfg, sizeof(cfg), qwen3_cfg_fmt, "false");
    put("acestep-5Hz-lm-1.7B/config.json", cfg);
    o.parts = PN_ACESTEP_LM;
    CHECK(pn_acestep_convert(&o) != 0, "untied head refused");
    snprintf(cfg, sizeof(cfg), qwen3_cfg_fmt, "true");
    put("acestep-5Hz-lm-1.7B/config.json", cfg);
    const char *qn[2] = {"embed_tokens.weight", "layers.0.self_attn.rotary.inv_freq"};
    const int64_t qs[2][3] = {{24, 4, 0}, {2, 0, 0}};
    const int qd[2] = {2, 1};
    write_st("acestep-5Hz-lm-1.7B/model.safetensors", qn, qs, qd, NULL, 2);
    CHECK(pn_acestep_convert(&o) != 0, "unmapped Qwen3 name refused");
}
