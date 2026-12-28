/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_convert_internal.h
 * @brief  Shared state of the Z-Image converter: the three parts' configs and shards, the
 *         output plan, and the source -> GGUF name map.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_ZIMAGE_CONVERT_INTERNAL_H
#define PN_ZIMAGE_CONVERT_INTERNAL_H

#include <stdint.h>

#include "safetensors/safetensors.h"
#include "tt/convert/ft_gguf_write.h"

#include "zimage_convert.h"

#define ZIC_MAX_SHARDS 8
#define ZIC_NAME_MAX   96

enum { ZIC_DIT = 0, ZIC_TE = 1, ZIC_VAE = 2, ZIC_PARTS = 3 };

/** One part's folder: every *.safetensors file in it, mmapped, in name order. */
typedef struct {
    char dir[1100];
    fs_file *shards[ZIC_MAX_SHARDS];
    char *shard_names[ZIC_MAX_SHARDS];
    int n_shards;
} zic_part;

/** The checkpoint's config numbers, read from the four config files. */
typedef struct {
    int dit_dim, dit_layers, dit_refiners, dit_heads, dit_kv_heads, dit_in_ch, dit_patch, dit_cap_dim;
    int dit_axes_dims[3], dit_axes_lens[3];
    float dit_rope_theta, dit_t_scale, dit_eps;
    int te_layers, te_hidden, te_ffn, te_heads, te_kv_heads, te_head_dim, te_vocab, te_ctx;
    float te_rope_theta, te_eps;
    int vae_ch[4], vae_layers_per_block, vae_latent_ch, vae_in_ch, vae_groups;
    float vae_scaling, vae_shift;
    float sched_shift;
    int sched_train_steps, sched_dynamic;
} zic_config;

/** The checkpoint. */
typedef struct {
    char dir[1024];
    zic_config cfg;
    zic_part part[ZIC_PARTS];
} zic_model;

int zic_model_open(zic_model *m, const char *dir);
void zic_model_close(zic_model *m);

/** Read a whole file under the model dir (NUL-terminated, caller frees), or NULL. */
char *zic_read_file(const zic_model *m, const char *rel, long *len);

/**
 * GGUF name of a source tensor of `part` into `out`. Returns 0 when kept, 1 when the converter
 * drops it (the text encoder's layer `te_drop_layer`), -1 when unknown or too long.
 */
int zic_gguf_name(int part, const char *src, int te_drop_layer, char *out, size_t cap);

/** One output tensor: its GGUF name and dims, and where it comes from. */
typedef struct {
    char name[ZIC_NAME_MAX];
    char src[ZIC_NAME_MAX];
    uint32_t n_dims;
    uint64_t dims[4];  /* GGUF order */
    int part, shard;
    fs_dtype src_dtype;
} zic_out;

/** The output plan: every kept tensor, DiT then text encoder then VAE, source order within each. */
typedef struct {
    zic_out *t;
    int n, cap, dropped;
} zic_plan;

int zic_plan_build(const zic_model *m, zic_plan *p);
void zic_plan_free(zic_plan *p);

/** The file's metadata (general, per-part hyperparameters, scheduler, tokenizer). 0 or -1. */
int zic_metadata(const zic_model *m, const pn_zimconv_opts *o, ft_gguf_kv_buffer *kv);

#endif /* PN_ZIMAGE_CONVERT_INTERNAL_H */
