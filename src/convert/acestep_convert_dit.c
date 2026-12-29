/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert_dit.c
 * @brief  acestep-v15-turbo.gguf: the DiT, condition encoder, tokenizer / detokenizer and null condition,
 *         BF16 bytes as stored under their HF names; `silence_latent` F32 [15000, 64] (time-major, from the
 *         .pt's [1, 64, 15000]); hyper-parameters as `acestep.<config key>`.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pth/pth.h"

#include "../formats/gguf_kv_write.h"

#define SILENCE_CH 64
#define SILENCE_T 15000

typedef struct {
    const ace_part_src *p;
    const pn_gguf_stream_tensor *tab;
    const float *silence_tm;   /* [SILENCE_T][SILENCE_CH] */
} dit_ctx;

static int produce_dit(void *vctx, int i, pn_gguf_stream *w)
{
    const dit_ctx *c = vctx;
    if (strcmp(c->tab[i].name, "silence_latent") == 0)
        return ace_stream_bytes(w, c->silence_tm, sizeof(float) * SILENCE_CH * SILENCE_T);
    fs_tensor_info *info = fs_get_info(c->p->st, c->tab[i].name);
    const void *data = fs_get_data(c->p->st, c->tab[i].name);
    int rc = info && data ? ace_stream_bytes(w, data, info->data_size) : -1;
    fs_free_info(info);
    return rc;
}

/* The silence latent, time-major, from `<dir>/silence_latent.pt`. NULL (stderr) unless F32 [1, 64, 15000]. */
static float *load_silence(const char *dir)
{
    char path[1200];
    snprintf(path, sizeof(path), "%s/silence_latent.pt", dir);
    pt_file *pt = pt_open(path);
    const pt_tensor *t = pt && pt_tensor_count(pt) == 1 ? pt_tensor_at(pt, 0) : NULL;
    float *out = NULL;
    if (t && t->dtype == FS_DTYPE_F32 && t->ndim == 3 && t->shape[0] == 1 && t->shape[1] == SILENCE_CH &&
        t->shape[2] == SILENCE_T && t->data_size == sizeof(float) * SILENCE_CH * SILENCE_T &&
        (out = malloc(t->data_size)) != NULL) {
        const float *src = t->data;
        for (size_t ti = 0; ti < SILENCE_T; ti++)
            for (size_t ch = 0; ch < SILENCE_CH; ch++)
                out[ti * SILENCE_CH + ch] = src[ch * SILENCE_T + ti];
    } else {
        fprintf(stderr, "acestep_convert: %s is not one F32 [1, 64, 15000] tensor\n", path);
    }
    if (pt)
        pt_close(pt);
    return out;
}

/* acestep.<key> for the config fields the loader reads. */
static int dit_hparams(const ace_part_src *p, ft_gguf_kv_buffer *kv)
{
    static const char *const ints[] = {
        "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
        "num_hidden_layers", "num_audio_decoder_hidden_layers", "num_lyric_encoder_hidden_layers",
        "num_timbre_encoder_hidden_layers", "num_attention_pooler_hidden_layers", "in_channels",
        "audio_acoustic_hidden_dim", "text_hidden_dim", "timbre_hidden_dim", "timbre_fix_frame", "patch_size",
        "pool_window_size", "sliding_window", "fsq_dim", "fsq_input_num_quantizers", "max_position_embeddings",
    };
    char key[96];
    for (size_t i = 0; i < sizeof(ints) / sizeof(ints[0]); i++) {
        int v = ace_cfg_int(p, ints[i], -1);
        if (v < 0) {
            fprintf(stderr, "acestep_convert: config.json has no %s\n", ints[i]);
            return -1;
        }
        snprintf(key, sizeof(key), "acestep.%s", ints[i]);
        ft_gguf_kv_add_u32(kv, key, (uint32_t)v);
    }
    ft_gguf_kv_add_f32(kv, "acestep.rms_norm_eps", (float)ace_cfg_num(p, "rms_norm_eps", 1e-6));
    ft_gguf_kv_add_f32(kv, "acestep.rope_theta", (float)ace_cfg_num(p, "rope_theta", 1e6));
    pn_gguf_kv_add_bool(kv, "acestep.is_turbo", jr_as_bool(jr_object_get(p->cfg, "is_turbo"), false));
    const char *ver = jr_as_string(jr_object_get(p->cfg, "model_version"));
    ft_gguf_kv_add_string(kv, "acestep.model_version", ver ? ver : "");
    const jr_value *lt = jr_object_get(p->cfg, "layer_types"), *lv = jr_object_get(p->cfg, "fsq_input_levels");
    int n_lt = jr_array_len(lt), n_lv = jr_array_len(lv);
    if (n_lt <= 0 || n_lt > 64 || n_lv <= 0 || n_lv > 16)
        return -1;
    int32_t sliding[64], levels[16];
    for (int i = 0; i < n_lt; i++) {
        const char *s = jr_as_string(jr_array_get(lt, i));
        sliding[i] = s && strcmp(s, "sliding_attention") == 0;
    }
    for (int i = 0; i < n_lv; i++)
        levels[i] = (int32_t)jr_as_number(jr_array_get(lv, i), 0);
    pn_gguf_kv_add_arr(kv, "acestep.sliding_layers", GGUF_TYPE_INT32, sliding, (uint64_t)n_lt);
    pn_gguf_kv_add_arr(kv, "acestep.fsq_input_levels", GGUF_TYPE_INT32, levels, (uint64_t)n_lv);
    ft_gguf_kv_add_u32(kv, "acestep.silence_frames", SILENCE_T);
    return kv->failed ? -1 : 0;
}

/* The table: every safetensors tensor (BF16, GGUF dims) + silence_latent. Returns the count or -1. */
static int dit_table(const ace_part_src *p, pn_gguf_stream_tensor *tab)
{
    int n = 0;
    for (int i = 0; i < p->n_names; i++) {
        fs_tensor_info *info = fs_get_info(p->st, p->names[i]);
        int ok = info && info->dtype == FS_DTYPE_BF16 && info->ndim >= 1 && info->ndim <= 4;
        if (ok) {
            tab[n].name = p->names[i];
            tab[n].type = GGUF_QUANT_BF16;
            ace_gguf_dims(info, &tab[n]);
            n++;
        }
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "acestep_convert: %s is not a BF16 tensor of 1-4 dims\n", p->names[i]);
            return -1;
        }
    }
    tab[n] = (pn_gguf_stream_tensor){"silence_latent", 2, {SILENCE_CH, SILENCE_T, 1, 1}, GGUF_QUANT_F32};
    return n + 1;
}

int ace_convert_dit(const pn_acestep_conv_opts *o, const char *out_path)
{
    ace_part_src p;
    ft_gguf_kv_buffer kv = {0};
    char cfg[1200], pt[1200];
    int rc = -1;
    if (ace_part_open(&p, o->hf_dir, "acestep-v15-turbo", "model.safetensors") != 0)
        return -1;
    float *silence = load_silence(p.dir);
    pn_gguf_stream_tensor *tab = calloc((size_t)p.n_names + 1, sizeof(*tab));
    snprintf(cfg, sizeof(cfg), "%s/config.json", p.dir);
    snprintf(pt, sizeof(pt), "%s/silence_latent.pt", p.dir);
    ace_sources src = {{cfg, p.st_path, pt},
                       {"acestep-v15-turbo/config.json", "acestep-v15-turbo/model.safetensors",
                        "acestep-v15-turbo/silence_latent.pt"}, 3};
    int n = silence && tab ? dit_table(&p, tab) : -1;
    if (n > 0) {
        ft_gguf_kv_add_string(&kv, "general.architecture", "acestep-dit");
        ft_gguf_kv_add_string(&kv, "general.name", "ACE-Step 1.5 turbo");
        ft_gguf_kv_add_string(&kv, "general.license", "mit");
        if (dit_hparams(&p, &kv) == 0 && ace_provenance_kv(&src, o->source, &kv) == 0) {
            dit_ctx ctx = {&p, tab, silence};
            printf("acestep-dit: %d tensors\n", n);
            rc = ace_write_gguf(out_path, &kv, tab, n, produce_dit, &ctx);
        }
    }
    free(tab);
    free(silence);
    ft_gguf_kv_free(&kv);
    ace_part_close(&p);
    return rc;
}
