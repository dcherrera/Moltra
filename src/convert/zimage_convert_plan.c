/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_convert_plan.c
 * @brief  Z-Image converter output plan: the source -> GGUF name map and the tensor list
 *         (GGUF dims, source part / shard / dtype).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "zimage_convert_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* HF Qwen3 layer tensor suffix -> llama.cpp suffix. */
static const char *const TE_MAP[][2] = {
    { "input_layernorm.weight", "attn_norm.weight" },
    { "post_attention_layernorm.weight", "ffn_norm.weight" },
    { "self_attn.q_proj.weight", "attn_q.weight" },
    { "self_attn.k_proj.weight", "attn_k.weight" },
    { "self_attn.v_proj.weight", "attn_v.weight" },
    { "self_attn.o_proj.weight", "attn_output.weight" },
    { "self_attn.q_norm.weight", "attn_q_norm.weight" },
    { "self_attn.k_norm.weight", "attn_k_norm.weight" },
    { "mlp.gate_proj.weight", "ffn_gate.weight" },
    { "mlp.up_proj.weight", "ffn_up.weight" },
    { "mlp.down_proj.weight", "ffn_down.weight" },
};

static int put(char *out, size_t cap, const char *a, const char *b, const char *c) {
    int n = snprintf(out, cap, "%s%s%s", a, b, c);
    return n < 0 || (size_t)n >= cap ? -1 : 0;
}

static int te_name(const char *src, int drop_layer, char *out, size_t cap) {
    if (strcmp(src, "model.embed_tokens.weight") == 0)
        return put(out, cap, "token_embd.weight", "", "");
    if (strcmp(src, "model.norm.weight") == 0)
        return put(out, cap, "output_norm.weight", "", "");
    int layer = -1, used = 0;
    if (sscanf(src, "model.layers.%d.%n", &layer, &used) != 1 || used == 0 || layer < 0)
        return -1;
    for (size_t i = 0; i < sizeof(TE_MAP) / sizeof(TE_MAP[0]); i++) {
        if (strcmp(src + used, TE_MAP[i][0]) != 0)
            continue;
        if (layer == drop_layer)
            return 1;
        char blk[32];
        snprintf(blk, sizeof(blk), "blk.%d.", layer);
        return put(out, cap, blk, TE_MAP[i][1], "");
    }
    return -1;
}

int zic_gguf_name(int part, const char *src, int te_drop_layer, char *out, size_t cap) {
    static const char *const short_of[2][2] = { { "all_x_embedder.2-1.", "x_embedder." },
                                                { "all_final_layer.2-1.", "final_layer." } };
    if (!src || !out || cap == 0)
        return -1;
    if (part == ZIC_TE)
        return te_name(src, te_drop_layer, out, cap);
    if (part == ZIC_VAE)
        return put(out, cap, "vae.", src, "");
    if (part != ZIC_DIT)
        return -1;
    for (int i = 0; i < 2; i++) {
        size_t n = strlen(short_of[i][0]);
        if (strncmp(src, short_of[i][0], n) == 0)
            return put(out, cap, "dit.", short_of[i][1], src + n);
    }
    return put(out, cap, "dit.", src, "");
}

static int plan_push(zic_plan *p, const zic_out *t) {
    if (p->n == p->cap) {
        int cap = p->cap ? p->cap * 2 : 512;
        zic_out *grown = realloc(p->t, (size_t)cap * sizeof(*grown));
        if (!grown)
            return -1;
        p->t = grown;
        p->cap = cap;
    }
    p->t[p->n++] = *t;
    return 0;
}

/* One source tensor into the plan (or counted as dropped). */
static int plan_one(const zic_model *m, zic_plan *p, int part, int shard, const char *src) {
    zic_out t;
    memset(&t, 0, sizeof(t));
    int keep = zic_gguf_name(part, src, m->cfg.te_layers - 1, t.name, sizeof(t.name));
    if (keep == 1) {
        p->dropped++;
        return 0;
    }
    fs_tensor_info *info = fs_get_info(m->part[part].shards[shard], src);
    int rc = -1;
    if (keep != 0 || !info || info->ndim < 1 || info->ndim > 4 || strlen(src) >= sizeof(t.src)) {
        fprintf(stderr, "zimage_convert: no GGUF name for %s\n", src);
    } else if (info->dtype != FS_DTYPE_BF16 && info->dtype != FS_DTYPE_F32) {
        fprintf(stderr, "zimage_convert: %s is neither BF16 nor F32\n", src);
    } else {
        snprintf(t.src, sizeof(t.src), "%s", src);
        t.n_dims = (uint32_t)info->ndim;
        for (int d = 0; d < info->ndim; d++)
            t.dims[d] = (uint64_t)info->shape[info->ndim - 1 - d];
        t.part = part;
        t.shard = shard;
        t.src_dtype = info->dtype;
        rc = plan_push(p, &t);
    }
    fs_free_info(info);
    return rc;
}

int zic_plan_build(const zic_model *m, zic_plan *p) {
    memset(p, 0, sizeof(*p));
    for (int part = 0; part < ZIC_PARTS; part++) {
        for (int s = 0; s < m->part[part].n_shards; s++) {
            int count = 0;
            const char **names = fs_tensor_names(m->part[part].shards[s], &count);
            int rc = names ? 0 : -1;
            for (int i = 0; rc == 0 && i < count; i++)
                rc = plan_one(m, p, part, s, names[i]);
            free((void *)names);
            if (rc != 0) {
                zic_plan_free(p);
                return -1;
            }
        }
    }
    return 0;
}

void zic_plan_free(zic_plan *p) {
    free(p->t);
    memset(p, 0, sizeof(*p));
}
