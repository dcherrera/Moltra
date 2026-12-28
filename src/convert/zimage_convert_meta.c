/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_convert_meta.c
 * @brief  Z-Image converter metadata: general keys, DiT / text encoder / VAE / scheduler
 *         hyperparameters, the byte-level BPE tokenizer and chat template, and the source
 *         provenance (repo, revision, sha256 of every file read).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tt/convert/ft_sha256.h"

#include "../formats/gguf_kv_write.h"
#include "../serve/json_reader.h"

/* What the pipeline wraps a prompt in: the chat template rendered for one user turn with
 * add_generation_prompt and enable_thinking on (no think block). */
#define ZIC_PROMPT_PREFIX "<|im_start|>user\n"
#define ZIC_PROMPT_SUFFIX "<|im_end|>\n<|im_start|>assistant\n"
#define ZIC_MAX_PROMPT_TOKENS 512
#define ZIC_SEQ_MULTI_OF 32
#define ZIC_TURBO_STEPS 8

static void u32(ft_gguf_kv_buffer *kv, const char *k, int v) { ft_gguf_kv_add_u32(kv, k, (uint32_t)v); }

static void i32s(ft_gguf_kv_buffer *kv, const char *k, const int *v, int n) {
    int32_t a[8];
    for (int i = 0; i < n && i < 8; i++)
        a[i] = v[i];
    pn_gguf_kv_add_arr(kv, k, GGUF_TYPE_INT32, a, (uint64_t)n);
}

static void hparams(const zic_config *c, ft_gguf_kv_buffer *kv) {
    u32(kv, "zimage.dit.embedding_length", c->dit_dim);
    u32(kv, "zimage.dit.block_count", c->dit_layers);
    u32(kv, "zimage.dit.refiner_block_count", c->dit_refiners);
    u32(kv, "zimage.dit.attention.head_count", c->dit_heads);
    u32(kv, "zimage.dit.attention.head_count_kv", c->dit_kv_heads);
    u32(kv, "zimage.dit.in_channels", c->dit_in_ch);
    u32(kv, "zimage.dit.patch_size", c->dit_patch);
    u32(kv, "zimage.dit.caption_feature_length", c->dit_cap_dim);
    u32(kv, "zimage.dit.seq_multiple_of", ZIC_SEQ_MULTI_OF);
    i32s(kv, "zimage.dit.rope.axes_dims", c->dit_axes_dims, 3);
    i32s(kv, "zimage.dit.rope.axes_lens", c->dit_axes_lens, 3);
    ft_gguf_kv_add_f32(kv, "zimage.dit.rope.freq_base", c->dit_rope_theta);
    ft_gguf_kv_add_f32(kv, "zimage.dit.t_scale", c->dit_t_scale);
    ft_gguf_kv_add_f32(kv, "zimage.dit.attention.layer_norm_rms_epsilon", c->dit_eps);
    u32(kv, "zimage.te.block_count", c->te_layers - 1);
    u32(kv, "zimage.te.source_block_count", c->te_layers);
    u32(kv, "zimage.te.embedding_length", c->te_hidden);
    u32(kv, "zimage.te.feed_forward_length", c->te_ffn);
    u32(kv, "zimage.te.attention.head_count", c->te_heads);
    u32(kv, "zimage.te.attention.head_count_kv", c->te_kv_heads);
    u32(kv, "zimage.te.attention.key_length", c->te_head_dim);
    u32(kv, "zimage.te.attention.value_length", c->te_head_dim);
    u32(kv, "zimage.te.vocab_size", c->te_vocab);
    u32(kv, "zimage.te.context_length", c->te_ctx);
    u32(kv, "zimage.te.max_prompt_tokens", ZIC_MAX_PROMPT_TOKENS);
    ft_gguf_kv_add_f32(kv, "zimage.te.rope.freq_base", c->te_rope_theta);
    ft_gguf_kv_add_f32(kv, "zimage.te.attention.layer_norm_rms_epsilon", c->te_eps);
    ft_gguf_kv_add_string(kv, "zimage.te.prompt_prefix", ZIC_PROMPT_PREFIX);
    ft_gguf_kv_add_string(kv, "zimage.te.prompt_suffix", ZIC_PROMPT_SUFFIX);
    i32s(kv, "zimage.vae.block_out_channels", c->vae_ch, 4);
    u32(kv, "zimage.vae.layers_per_block", c->vae_layers_per_block);
    u32(kv, "zimage.vae.latent_channels", c->vae_latent_ch);
    u32(kv, "zimage.vae.in_channels", c->vae_in_ch);
    u32(kv, "zimage.vae.norm_groups", c->vae_groups);
    ft_gguf_kv_add_f32(kv, "zimage.vae.scaling_factor", c->vae_scaling);
    ft_gguf_kv_add_f32(kv, "zimage.vae.shift_factor", c->vae_shift);
    ft_gguf_kv_add_f32(kv, "zimage.sched.shift", c->sched_shift);
    u32(kv, "zimage.sched.train_timesteps", c->sched_train_steps);
    pn_gguf_kv_add_bool(kv, "zimage.sched.dynamic_shifting", c->sched_dynamic != 0);
    u32(kv, "zimage.sched.steps", ZIC_TURBO_STEPS);
}

/* tokens / types padded to the vocab; strings owned by the parsed tree or by own[] */
static int vocab_arrays(const jr_value *tj, int n, const char **tok, int32_t *type, char **own) {
    const jr_value *vocab = jr_object_get(jr_object_get(tj, "model"), "vocab");
    const jr_value *added = jr_object_get(tj, "added_tokens");
    for (int i = 0; i < jr_object_member_count(vocab); i++) {
        const int id = (int)jr_as_number(jr_object_value_at(vocab, i), -1);
        if (id < 0 || id >= n)
            return -1;
        tok[id] = jr_object_key_at(vocab, i);
        type[id] = 1;
    }
    for (int i = 0; i < jr_array_len(added); i++) {
        const jr_value *a = jr_array_get(added, i);
        const int id = (int)jr_as_number(jr_object_get(a, "id"), -1);
        if (id < 0 || id >= n || !(tok[id] = jr_as_string(jr_object_get(a, "content"))))
            return -1;
        type[id] = jr_as_bool(jr_object_get(a, "special"), false) ? 3 : 4;
    }
    for (int id = 0; id < n; id++) {
        if (tok[id])
            continue;
        char buf[32];
        snprintf(buf, sizeof(buf), "[PAD%d]", id);
        if (!(own[id] = strdup(buf)))
            return -1;
        tok[id] = own[id];
        type[id] = 5;
    }
    return 0;
}

/* Merges as "a b" strings: the string form as is, the pair form joined (own[] keeps them). */
static int merge_strings(const jr_value *merges, const char **mg, char **own) {
    for (int i = 0; i < jr_array_len(merges); i++) {
        const jr_value *e = jr_array_get(merges, i);
        if ((mg[i] = jr_as_string(e)) != NULL)
            continue;
        const char *a = jr_as_string(jr_array_get(e, 0)), *b = jr_as_string(jr_array_get(e, 1));
        if (!a || !b || jr_array_len(e) != 2 || !(own[i] = malloc(strlen(a) + strlen(b) + 2)))
            return -1;
        sprintf(own[i], "%s %s", a, b);
        mg[i] = own[i];
    }
    return 0;
}

static int token_id(const char **tok, int n, const char *want) {
    for (int i = 0; want && i < n; i++)
        if (strcmp(tok[i], want) == 0)
            return i;
    return -1;
}

static int tokenizer(const zic_model *m, ft_gguf_kv_buffer *kv) {
    const int n = m->cfg.te_vocab;
    char *tj_txt = zic_read_file(m, "tokenizer/tokenizer.json", NULL);
    char *tc_txt = zic_read_file(m, "tokenizer/tokenizer_config.json", NULL);
    jr_value *tj = tj_txt ? jr_parse(tj_txt) : NULL, *tc = tc_txt ? jr_parse(tc_txt) : NULL;
    const jr_value *merges = jr_object_get(jr_object_get(tj, "model"), "merges");
    const int nm = jr_array_len(merges);
    const char **tok = calloc((size_t)n, sizeof(*tok)), **mg = calloc((size_t)nm + 1, sizeof(*mg));
    char **own = calloc((size_t)n, sizeof(*own)), **own_mg = calloc((size_t)nm + 1, sizeof(*own_mg));
    int32_t *type = calloc((size_t)n, sizeof(*type));
    const char *tmpl = jr_as_string(jr_object_get(tc, "chat_template"));
    int rc = -1;
    if (!tj || !tc || !tok || !mg || !own || !own_mg || !type || !tmpl || vocab_arrays(tj, n, tok, type, own) != 0 ||
        merge_strings(merges, mg, own_mg) != 0) {
        fprintf(stderr, "zimage_convert: cannot read tokenizer/tokenizer.json or tokenizer_config.json\n");
        goto out;
    }
    const int eos = token_id(tok, n, jr_as_string(jr_object_get(tc, "eos_token")));
    const int pad = token_id(tok, n, jr_as_string(jr_object_get(tc, "pad_token")));
    if (eos < 0 || pad < 0) {
        fprintf(stderr, "zimage_convert: tokenizer_config eos_token / pad_token not in the vocab\n");
        goto out;
    }
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.model", "gpt2");
    ft_gguf_kv_add_string(kv, "tokenizer.ggml.pre", "qwen2");
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.tokens", tok, (uint64_t)n);
    pn_gguf_kv_add_arr(kv, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, type, (uint64_t)n);
    pn_gguf_kv_add_arr_str(kv, "tokenizer.ggml.merges", mg, (uint64_t)nm);
    u32(kv, "tokenizer.ggml.eos_token_id", eos);
    u32(kv, "tokenizer.ggml.padding_token_id", pad);
    pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_bos_token", false);
    pn_gguf_kv_add_bool(kv, "tokenizer.ggml.add_eos_token", false);
    ft_gguf_kv_add_string(kv, "tokenizer.chat_template", tmpl);
    rc = 0;
out:
    for (int i = 0; own && i < n; i++)
        free(own[i]);
    for (int i = 0; own_mg && i < nm; i++)
        free(own_mg[i]);
    free(own);
    free(own_mg);
    free((void *)tok);
    free((void *)mg);
    free(type);
    jr_free(tj);
    jr_free(tc);
    free(tj_txt);
    free(tc_txt);
    return rc == 0 && !kv->failed ? 0 : -1;
}

/* sha256 hex of one file, or -1. */
static int sha256_file(const char *path, char hex[2 * FT_SHA256_BYTES + 1]) {
    FILE *f = fopen(path, "rb");
    unsigned char *buf = f ? malloc((size_t)8 << 20) : NULL;
    if (!buf) {
        if (f)
            fclose(f);
        return -1;
    }
    ft_sha256_ctx ctx;
    unsigned char dig[FT_SHA256_BYTES];
    size_t n;
    ft_sha256_init(&ctx);
    while ((n = fread(buf, 1, (size_t)8 << 20, f)) > 0)
        ft_sha256_update(&ctx, buf, n);
    int bad = ferror(f);
    ft_sha256_final(&ctx, dig);
    ft_sha256_hex(dig, hex);
    free(buf);
    fclose(f);
    return bad ? -1 : 0;
}

/* Every file the converter reads, relative to the model dir; the shard names come from the parts. */
static int provenance(const zic_model *m, const pn_zimconv_opts *o, ft_gguf_kv_buffer *kv) {
    static const char *const fixed[] = { "transformer/config.json", "text_encoder/config.json", "vae/config.json",
                                         "scheduler/scheduler_config.json", "tokenizer/tokenizer.json",
                                         "tokenizer/tokenizer_config.json" };
    static const char *const part_dir[ZIC_PARTS] = { "transformer", "text_encoder", "vae" };
    enum { MAXF = 6 + ZIC_PARTS * ZIC_MAX_SHARDS };
    char names[MAXF][160], sums[MAXF][2 * FT_SHA256_BYTES + 1];
    const char *np[MAXF], *sp[MAXF];
    int n = 0;
    for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++)
        snprintf(names[n++], sizeof(names[0]), "%s", fixed[i]);
    for (int p = 0; p < ZIC_PARTS; p++)
        for (int s = 0; s < m->part[p].n_shards; s++)
            snprintf(names[n++], sizeof(names[0]), "%s/%s", part_dir[p], m->part[p].shard_names[s]);
    for (int i = 0; i < n; i++) {
        char path[1400];
        const int pn = snprintf(path, sizeof(path), "%s/%s", m->dir, names[i]);
        if (pn < 0 || (size_t)pn >= sizeof(path)) {
            fprintf(stderr, "zimage_convert: path too long: %s/%s\n", m->dir, names[i]);
            return -1;
        }
        if (o->skip_source_sha256)
            snprintf(sums[i], sizeof(sums[i]), "-");
        else if (sha256_file(path, sums[i]) != 0) {
            fprintf(stderr, "zimage_convert: cannot hash %s\n", path);
            return -1;
        }
        np[i] = names[i];
        sp[i] = sums[i];
    }
    pn_gguf_kv_add_arr_str(kv, "zimage.source.files", np, (uint64_t)n);
    pn_gguf_kv_add_arr_str(kv, "zimage.source.sha256", sp, (uint64_t)n);
    if (o->source_repo)
        ft_gguf_kv_add_string(kv, "zimage.source.repo", o->source_repo);
    if (o->source_revision)
        ft_gguf_kv_add_string(kv, "zimage.source.revision", o->source_revision);
    return 0;
}

int zic_metadata(const zic_model *m, const pn_zimconv_opts *o, ft_gguf_kv_buffer *kv) {
    ft_gguf_kv_add_string(kv, "general.architecture", "zimage");
    ft_gguf_kv_add_string(kv, "general.type", "model");
    ft_gguf_kv_add_string(kv, "general.name", "Z-Image-Turbo");
    ft_gguf_kv_add_string(kv, "general.license", "apache-2.0");
    ft_gguf_kv_add_u32(kv, "general.quantization_version", 2);
    ft_gguf_kv_add_u32(kv, "general.file_type", 32);   /* all BF16 */
    hparams(&m->cfg, kv);
    if (tokenizer(m, kv) != 0 || provenance(m, o, kv) != 0)
        return -1;
    return kv->failed ? -1 : 0;
}
