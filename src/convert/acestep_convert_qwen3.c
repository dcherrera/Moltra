/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert_qwen3.c
 * @brief  The two Qwen3 dense parts of ACE-Step (the 5 Hz LM planner and the Qwen3-Embedding text encoder)
 *         as plain arch `qwen3` GGUFs that the existing loader runs: llama.cpp tensor names, BF16 bytes as
 *         stored, tied head (no `output.weight`), `qwen3.*` hyper-parameters and the byte-BPE tokenizer.
 *         No pooling type is written: ACE-Step reads every position's final hidden state.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"
#include "hf_bpe_tokenizer.h"

#define NAME_CAP 96

/* llama.cpp name of an HF Qwen3 tensor (no `model.` prefix in these checkpoints). 0 or -1. */
static int qwen3_gguf_name(const char *hf, char *dst, size_t cap)
{
    static const char *const map[][2] = {
        {"input_layernorm.weight", "attn_norm.weight"},    {"post_attention_layernorm.weight", "ffn_norm.weight"},
        {"self_attn.q_proj.weight", "attn_q.weight"},      {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},      {"self_attn.o_proj.weight", "attn_output.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"}, {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"mlp.gate_proj.weight", "ffn_gate.weight"},       {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
    };
    int layer = -1, used = 0;
    if (strcmp(hf, "embed_tokens.weight") == 0)
        return snprintf(dst, cap, "token_embd.weight") < (int)cap ? 0 : -1;
    if (strcmp(hf, "norm.weight") == 0)
        return snprintf(dst, cap, "output_norm.weight") < (int)cap ? 0 : -1;
    if (sscanf(hf, "layers.%d.%n", &layer, &used) != 1 || layer < 0 || used == 0)
        return -1;
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++)
        if (strcmp(hf + used, map[i][0]) == 0)
            return snprintf(dst, cap, "blk.%d.%s", layer, map[i][1]) < (int)cap ? 0 : -1;
    return -1;
}

typedef struct {
    const ace_part_src *p;
    const char **src;
} qwen3_ctx;

static int produce_qwen3(void *vctx, int i, pn_gguf_stream *w)
{
    const qwen3_ctx *c = vctx;
    fs_tensor_info *info = fs_get_info(c->p->st, c->src[i]);
    const void *data = fs_get_data(c->p->st, c->src[i]);
    int rc = info && data ? ace_stream_bytes(w, data, info->data_size) : -1;
    fs_free_info(info);
    return rc;
}

static int qwen3_table(const ace_part_src *p, pn_gguf_stream_tensor *tab, char (*names)[NAME_CAP], const char **src)
{
    for (int i = 0; i < p->n_names; i++) {
        fs_tensor_info *info = fs_get_info(p->st, p->names[i]);
        int ok = info && info->dtype == FS_DTYPE_BF16 && info->ndim >= 1 && info->ndim <= 4 &&
                 qwen3_gguf_name(p->names[i], names[i], NAME_CAP) == 0;
        if (ok) {
            tab[i].name = names[i];
            tab[i].type = GGUF_QUANT_BF16;
            ace_gguf_dims(info, &tab[i]);
            src[i] = p->names[i];
        }
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "acestep_convert: %s is not a BF16 Qwen3 tensor this converter maps\n", p->names[i]);
            return -1;
        }
    }
    return p->n_names;
}

static int qwen3_hparams(const ace_part_src *p, ft_gguf_kv_buffer *kv)
{
    int layers = ace_cfg_int(p, "num_hidden_layers", 0), hidden = ace_cfg_int(p, "hidden_size", 0);
    int ffn = ace_cfg_int(p, "intermediate_size", 0), heads = ace_cfg_int(p, "num_attention_heads", 0);
    int kvh = ace_cfg_int(p, "num_key_value_heads", 0), hd = ace_cfg_int(p, "head_dim", 0);
    int ctx = ace_cfg_int(p, "max_position_embeddings", 0), vocab = ace_cfg_int(p, "vocab_size", 0);
    if (!layers || !hidden || !ffn || !heads || !kvh || !hd || !ctx || !vocab ||
        !jr_as_bool(jr_object_get(p->cfg, "tie_word_embeddings"), false))
        return -1;
    ft_gguf_kv_add_u32(kv, "qwen3.block_count", (uint32_t)layers);
    ft_gguf_kv_add_u32(kv, "qwen3.context_length", (uint32_t)ctx);
    ft_gguf_kv_add_u32(kv, "qwen3.embedding_length", (uint32_t)hidden);
    ft_gguf_kv_add_u32(kv, "qwen3.feed_forward_length", (uint32_t)ffn);
    ft_gguf_kv_add_u32(kv, "qwen3.attention.head_count", (uint32_t)heads);
    ft_gguf_kv_add_u32(kv, "qwen3.attention.head_count_kv", (uint32_t)kvh);
    ft_gguf_kv_add_u32(kv, "qwen3.attention.key_length", (uint32_t)hd);
    ft_gguf_kv_add_u32(kv, "qwen3.attention.value_length", (uint32_t)hd);
    ft_gguf_kv_add_f32(kv, "qwen3.attention.layer_norm_rms_epsilon", (float)ace_cfg_num(p, "rms_norm_eps", 1e-6));
    ft_gguf_kv_add_f32(kv, "qwen3.rope.freq_base", (float)ace_cfg_num(p, "rope_theta", 1e6));
    ft_gguf_kv_add_u32(kv, "qwen3.vocab_size", (uint32_t)vocab);
    return kv->failed ? -1 : vocab;
}

/* The source files that exist among config, weights and tokenizer files, for provenance. */
static void qwen3_sources(const ace_part_src *p, const char *sub, ace_sources *s, char (*paths)[1200],
                          char (*names)[160])
{
    static const char *const files[] = {"config.json", "model.safetensors", "vocab.json", "merges.txt",
                                        "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json",
                                        "chat_template.jinja"};
    s->n = 0;
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
        snprintf(paths[s->n], 1200, "%s/%s", p->dir, files[i]);
        FILE *f = fopen(paths[s->n], "rb");
        if (!f)
            continue;
        fclose(f);
        snprintf(names[s->n], 160, "%s/%s", sub, files[i]);
        s->paths[s->n] = paths[s->n];
        s->names[s->n] = names[s->n];
        s->n++;
    }
}

int ace_convert_qwen3(const pn_acestep_conv_opts *o, const char *sub, const char *out_path, const char *name)
{
    static char paths[ACE_MAX_SOURCES][1200], snames[ACE_MAX_SOURCES][160];
    ace_part_src p;
    ft_gguf_kv_buffer kv = {0};
    ace_sources s;
    char err[256] = "";
    int rc = -1;
    if (ace_part_open(&p, o->hf_dir, sub, "model.safetensors") != 0)
        return -1;
    pn_gguf_stream_tensor *tab = calloc((size_t)p.n_names, sizeof(*tab));
    char (*names)[NAME_CAP] = calloc((size_t)p.n_names, NAME_CAP);
    const char **src = calloc((size_t)p.n_names, sizeof(*src));
    int n = tab && names && src ? qwen3_table(&p, tab, names, src) : -1;
    ft_gguf_kv_add_string(&kv, "general.architecture", "qwen3");
    ft_gguf_kv_add_string(&kv, "general.name", name);
    int vocab = n > 0 ? qwen3_hparams(&p, &kv) : -1;
    qwen3_sources(&p, sub, &s, paths, snames);
    if (n > 0 && vocab <= 0)
        fprintf(stderr, "acestep_convert: %s/config.json: missing hyper-parameters or an untied head\n", sub);
    else if (vocab > 0 && pn_hf_bpe_tokenizer_kv(p.dir, vocab, &kv, err, sizeof(err)) != 0)
        fprintf(stderr, "acestep_convert: %s tokenizer: %s\n", sub, err);
    else if (vocab > 0 && ace_provenance_kv(&s, o->source, &kv) == 0) {
        qwen3_ctx ctx = {&p, src};
        printf("qwen3 %s: %d tensors, vocab %d\n", sub, n, vocab);
        rc = ace_write_gguf(out_path, &kv, tab, n, produce_qwen3, &ctx);
    }
    free(tab);
    free(names);
    free(src);
    ft_gguf_kv_free(&kv);
    ace_part_close(&p);
    return rc;
}
