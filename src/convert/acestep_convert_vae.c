/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_convert_vae.c
 * @brief  oobleck-vae.gguf: the Oobleck VAE (encoder + decoder) with weight norm folded. Each `<conv>.weight_g`
 *         [d0, 1, 1] + `<conv>.weight_v` [d0, ...] pair becomes `<conv>.weight` F32 = g * v / ||v|| with the
 *         norm over every dim but 0 (torch weight_norm, dim=0; for a transposed conv d0 is in_channels),
 *         computed in double and rounded once. Biases and Snake alpha / beta stay BF16 as stored.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "acestep_convert_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../formats/gguf_kv_write.h"

#define NAME_CAP 128

typedef struct {
    const ace_part_src *p;
    const pn_gguf_stream_tensor *tab;
    const char **src;          /* source name per output (the weight_v of a fold) */
    const unsigned char *fold; /* 1 when output i is a folded conv */
} vae_ctx;

static int ends_with(const char *s, const char *suffix)
{
    size_t n = strlen(s), k = strlen(suffix);
    return n >= k && strcmp(s + n - k, suffix) == 0;
}

static float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Fold `<p>weight_g` / `<p>weight_v` (v_name) into F32 rows and stream them. */
static int stream_fold(const ace_part_src *p, const char *v_name, pn_gguf_stream *w)
{
    char g_name[NAME_CAP];
    snprintf(g_name, sizeof(g_name), "%.*sweight_g", (int)(strlen(v_name) - strlen("weight_v")), v_name);
    fs_tensor_info *vi = fs_get_info(p->st, v_name), *gi = fs_get_info(p->st, g_name);
    const uint16_t *v = fs_get_data(p->st, v_name), *g = fs_get_data(p->st, g_name);
    int rc = -1;
    if (vi && gi && v && g && gi->dtype == FS_DTYPE_BF16 && vi->dtype == FS_DTYPE_BF16 &&
        gi->data_size / 2 == (size_t)vi->shape[0]) {
        size_t rows = (size_t)vi->shape[0], per = vi->data_size / 2 / rows;
        float *row = malloc(per * sizeof(float));
        rc = row ? 0 : -1;
        for (size_t r = 0; r < rows && rc == 0; r++) {
            double ss = 0;
            for (size_t k = 0; k < per; k++) {
                double x = bf16_to_f32(v[r * per + k]);
                ss += x * x;
            }
            double scale = (double)bf16_to_f32(g[r]) / sqrt(ss);
            for (size_t k = 0; k < per; k++)
                row[k] = (float)(scale * bf16_to_f32(v[r * per + k]));
            rc = pn_gguf_stream_write(w, row, per * sizeof(float));
        }
        free(row);
    } else {
        fprintf(stderr, "acestep_convert: %s / %s are not a BF16 weight-norm pair\n", g_name, v_name);
    }
    fs_free_info(vi);
    fs_free_info(gi);
    return rc;
}

static int produce_vae(void *vctx, int i, pn_gguf_stream *w)
{
    const vae_ctx *c = vctx;
    if (c->fold[i])
        return stream_fold(c->p, c->src[i], w);
    fs_tensor_info *info = fs_get_info(c->p->st, c->src[i]);
    const void *data = fs_get_data(c->p->st, c->src[i]);
    int rc = info && data ? ace_stream_bytes(w, data, info->data_size) : -1;
    fs_free_info(info);
    return rc;
}

/* Build the output table; `names` holds the folded names. Returns the count or -1. */
static int vae_table(const ace_part_src *p, pn_gguf_stream_tensor *tab, char (*names)[NAME_CAP], const char **src,
                     unsigned char *fold)
{
    int n = 0;
    for (int i = 0; i < p->n_names; i++) {
        const char *name = p->names[i];
        if (ends_with(name, "weight_g"))
            continue;
        fs_tensor_info *info = fs_get_info(p->st, name);
        int ok = info && info->dtype == FS_DTYPE_BF16 && info->ndim >= 1 && info->ndim <= 4 &&
                 strlen(name) < NAME_CAP;
        if (ok) {
            fold[n] = (unsigned char)ends_with(name, "weight_v");
            /* "weight_v" -> "weight" */
            snprintf(names[n], NAME_CAP, "%.*s", (int)(strlen(name) - (fold[n] ? 2 : 0)), name);
            tab[n].name = names[n];
            tab[n].type = fold[n] ? GGUF_QUANT_F32 : GGUF_QUANT_BF16;
            ace_gguf_dims(info, &tab[n]);
            src[n] = name;
            n++;
        }
        fs_free_info(info);
        if (!ok) {
            fprintf(stderr, "acestep_convert: %s is not a BF16 tensor of 1-4 dims\n", name);
            return -1;
        }
    }
    return n;
}

/* oobleck.* from vae/config.json. */
static int vae_hparams(const ace_part_src *p, ft_gguf_kv_buffer *kv)
{
    static const char *const ints[] = {"audio_channels", "decoder_channels", "decoder_input_channels",
                                       "encoder_hidden_size", "sampling_rate"};
    char key[96];
    for (size_t i = 0; i < sizeof(ints) / sizeof(ints[0]); i++) {
        int v = ace_cfg_int(p, ints[i], -1);
        if (v <= 0)
            return -1;
        snprintf(key, sizeof(key), "oobleck.%s", ints[i]);
        ft_gguf_kv_add_u32(kv, key, (uint32_t)v);
    }
    const jr_value *cm = jr_object_get(p->cfg, "channel_multiples"), *dr = jr_object_get(p->cfg, "downsampling_ratios");
    int n = jr_array_len(cm), hop = 1;
    int32_t mult[8], ratio[8];
    if (n <= 0 || n > 8 || jr_array_len(dr) != n)
        return -1;
    for (int i = 0; i < n; i++) {
        mult[i] = (int32_t)jr_as_number(jr_array_get(cm, i), 0);
        ratio[i] = (int32_t)jr_as_number(jr_array_get(dr, i), 0);
        hop *= ratio[i];
    }
    pn_gguf_kv_add_arr(kv, "oobleck.channel_multiples", GGUF_TYPE_INT32, mult, (uint64_t)n);
    pn_gguf_kv_add_arr(kv, "oobleck.downsampling_ratios", GGUF_TYPE_INT32, ratio, (uint64_t)n);
    ft_gguf_kv_add_u32(kv, "oobleck.hop_length", (uint32_t)hop);
    return kv->failed ? -1 : 0;
}

int ace_convert_vae(const pn_acestep_conv_opts *o, const char *out_path)
{
    ace_part_src p;
    ft_gguf_kv_buffer kv = {0};
    char cfg[1200];
    int rc = -1;
    if (ace_part_open(&p, o->hf_dir, "vae", "diffusion_pytorch_model.safetensors") != 0)
        return -1;
    size_t cap = (size_t)p.n_names;
    pn_gguf_stream_tensor *tab = calloc(cap, sizeof(*tab));
    char (*names)[NAME_CAP] = calloc(cap, NAME_CAP);
    const char **src = calloc(cap, sizeof(*src));
    unsigned char *fold = calloc(cap, 1);
    snprintf(cfg, sizeof(cfg), "%s/config.json", p.dir);
    ace_sources s = {{cfg, p.st_path}, {"vae/config.json", "vae/diffusion_pytorch_model.safetensors"}, 2};
    int n = tab && names && src && fold ? vae_table(&p, tab, names, src, fold) : -1;
    if (n > 0) {
        ft_gguf_kv_add_string(&kv, "general.architecture", "oobleck-vae");
        ft_gguf_kv_add_string(&kv, "general.name", "ACE-Step 1.5 Oobleck VAE");
        ft_gguf_kv_add_string(&kv, "general.license", "mit");
        if (vae_hparams(&p, &kv) == 0 && ace_provenance_kv(&s, o->source, &kv) == 0) {
            vae_ctx ctx = {&p, tab, src, fold};
            printf("oobleck-vae: %d tensors\n", n);
            rc = ace_write_gguf(out_path, &kv, tab, n, produce_vae, &ctx);
        } else {
            fprintf(stderr, "acestep_convert: vae/config.json is missing a field\n");
        }
    }
    free(tab);
    free(names);
    free(src);
    free(fold);
    ft_gguf_kv_free(&kv);
    ace_part_close(&p);
    return rc;
}
