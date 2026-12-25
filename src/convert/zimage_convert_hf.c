/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   zimage_convert_hf.c
 * @brief  Z-Image converter input: the four config files and every part's mmapped shards.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#define _POSIX_C_SOURCE 200809L

#include "zimage_convert_internal.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../serve/json_reader.h"

static const char *const PART_DIR[ZIC_PARTS] = { "transformer", "text_encoder", "vae" };

char *zic_read_file(const zic_model *m, const char *rel, long *len) {
    char path[1400];
    snprintf(path, sizeof(path), "%s/%s", m->dir, rel);
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf) {
        buf[n] = 0;
        if (len)
            *len = n;
    }
    return buf;
}

static jr_value *parse_file(const zic_model *m, const char *rel) {
    char *txt = zic_read_file(m, rel, NULL);
    jr_value *v = txt ? jr_parse(txt) : NULL;
    free(txt);
    if (!v)
        fprintf(stderr, "zimage_convert: cannot read %s/%s\n", m->dir, rel);
    return v;
}

/* A required number; -1 (stderr) when absent. */
static int num(const jr_value *o, const char *file, const char *key, double *out) {
    const jr_value *v = jr_object_get(o, key);
    if (jr_kind(v) != JR_NUMBER) {
        fprintf(stderr, "zimage_convert: %s lacks %s\n", file, key);
        return -1;
    }
    *out = jr_as_number(v, 0);
    return 0;
}

static int inum(const jr_value *o, const char *file, const char *key, int *out) {
    double d = 0;
    int rc = num(o, file, key, &d);
    *out = (int)d;
    return rc;
}

static int fnum(const jr_value *o, const char *file, const char *key, float *out) {
    double d = 0;
    int rc = num(o, file, key, &d);
    *out = (float)d;
    return rc;
}

/* `n` numbers of the array `key`; -1 when absent or of another length. */
static int ints(const jr_value *o, const char *file, const char *key, int *out, int n) {
    const jr_value *a = jr_object_get(o, key);
    if (jr_array_len(a) != n) {
        fprintf(stderr, "zimage_convert: %s %s is not %d numbers\n", file, key, n);
        return -1;
    }
    for (int i = 0; i < n; i++)
        out[i] = (int)jr_as_number(jr_array_get(a, i), 0);
    return 0;
}

static int read_dit(zic_config *c, const jr_value *t) {
    static const char *f = "transformer/config.json";
    int patch[1] = { 0 };
    int rc = inum(t, f, "dim", &c->dit_dim) | inum(t, f, "n_layers", &c->dit_layers) |
             inum(t, f, "n_refiner_layers", &c->dit_refiners) | inum(t, f, "n_heads", &c->dit_heads) |
             inum(t, f, "n_kv_heads", &c->dit_kv_heads) | inum(t, f, "in_channels", &c->dit_in_ch) |
             inum(t, f, "cap_feat_dim", &c->dit_cap_dim) | fnum(t, f, "rope_theta", &c->dit_rope_theta) |
             fnum(t, f, "t_scale", &c->dit_t_scale) | fnum(t, f, "norm_eps", &c->dit_eps) |
             ints(t, f, "axes_dims", c->dit_axes_dims, 3) | ints(t, f, "axes_lens", c->dit_axes_lens, 3) |
             ints(t, f, "all_patch_size", patch, 1);
    c->dit_patch = patch[0];
    return rc ? -1 : 0;
}

static int read_te(zic_config *c, const jr_value *t) {
    static const char *f = "text_encoder/config.json";
    int rc = inum(t, f, "num_hidden_layers", &c->te_layers) | inum(t, f, "hidden_size", &c->te_hidden) |
             inum(t, f, "intermediate_size", &c->te_ffn) | inum(t, f, "num_attention_heads", &c->te_heads) |
             inum(t, f, "num_key_value_heads", &c->te_kv_heads) | inum(t, f, "head_dim", &c->te_head_dim) |
             inum(t, f, "vocab_size", &c->te_vocab) | inum(t, f, "max_position_embeddings", &c->te_ctx) |
             fnum(t, f, "rope_theta", &c->te_rope_theta) | fnum(t, f, "rms_norm_eps", &c->te_eps);
    if (rc == 0 && !jr_as_bool(jr_object_get(t, "tie_word_embeddings"), false)) {
        fprintf(stderr, "zimage_convert: %s: untied embeddings are not supported\n", f);
        rc = -1;
    }
    return rc ? -1 : 0;
}

static int read_vae(zic_config *c, const jr_value *t) {
    static const char *f = "vae/config.json";
    int rc = ints(t, f, "block_out_channels", c->vae_ch, 4) |
             inum(t, f, "layers_per_block", &c->vae_layers_per_block) |
             inum(t, f, "latent_channels", &c->vae_latent_ch) | inum(t, f, "in_channels", &c->vae_in_ch) |
             inum(t, f, "norm_num_groups", &c->vae_groups) | fnum(t, f, "scaling_factor", &c->vae_scaling) |
             fnum(t, f, "shift_factor", &c->vae_shift);
    if (rc == 0 && (jr_as_bool(jr_object_get(t, "use_quant_conv"), true) ||
                    jr_as_bool(jr_object_get(t, "use_post_quant_conv"), true) ||
                    !jr_as_bool(jr_object_get(t, "mid_block_add_attention"), false))) {
        fprintf(stderr, "zimage_convert: %s: quant convs or no mid attention are not supported\n", f);
        rc = -1;
    }
    return rc ? -1 : 0;
}

static int read_sched(zic_config *c, const jr_value *t) {
    static const char *f = "scheduler/scheduler_config.json";
    int rc = fnum(t, f, "shift", &c->sched_shift) | inum(t, f, "num_train_timesteps", &c->sched_train_steps);
    c->sched_dynamic = jr_as_bool(jr_object_get(t, "use_dynamic_shifting"), false);
    return rc ? -1 : 0;
}

static int read_configs(zic_model *m) {
    static const char *const file[4] = { "transformer/config.json", "text_encoder/config.json", "vae/config.json",
                                         "scheduler/scheduler_config.json" };
    int (*const read[4])(zic_config *, const jr_value *) = { read_dit, read_te, read_vae, read_sched };
    for (int i = 0; i < 4; i++) {
        jr_value *v = parse_file(m, file[i]);
        int rc = v ? read[i](&m->cfg, v) : -1;
        jr_free(v);
        if (rc != 0)
            return -1;
    }
    return 0;
}

static int cmp_str(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* Every *.safetensors file of the part's folder, mmapped, in name order. */
static int open_part(zic_part *p, const char *root, const char *sub) {
    snprintf(p->dir, sizeof(p->dir), "%s/%s", root, sub);
    DIR *d = opendir(p->dir);
    if (!d) {
        fprintf(stderr, "zimage_convert: cannot open %s\n", p->dir);
        return -1;
    }
    for (struct dirent *e; (e = readdir(d)) != NULL;) {
        size_t len = strlen(e->d_name);
        if (len > 12 && strcmp(e->d_name + len - 12, ".safetensors") == 0 && p->n_shards < ZIC_MAX_SHARDS)
            p->shard_names[p->n_shards++] = strdup(e->d_name);
    }
    closedir(d);
    qsort(p->shard_names, (size_t)p->n_shards, sizeof(p->shard_names[0]), cmp_str);
    for (int i = 0; i < p->n_shards; i++) {
        char path[1400];
        snprintf(path, sizeof(path), "%s/%s", p->dir, p->shard_names[i] ? p->shard_names[i] : "");
        if (!p->shard_names[i] || !(p->shards[i] = fs_open(path))) {
            fprintf(stderr, "zimage_convert: cannot read %s\n", path);
            return -1;
        }
    }
    if (p->n_shards == 0)
        fprintf(stderr, "zimage_convert: no safetensors in %s\n", p->dir);
    return p->n_shards > 0 ? 0 : -1;
}

int zic_model_open(zic_model *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    int rc = read_configs(m);
    for (int i = 0; rc == 0 && i < ZIC_PARTS; i++)
        rc = open_part(&m->part[i], dir, PART_DIR[i]);
    if (rc != 0)
        zic_model_close(m);
    return rc;
}

void zic_model_close(zic_model *m) {
    for (int i = 0; i < ZIC_PARTS; i++) {
        for (int s = 0; s < m->part[i].n_shards; s++) {
            if (m->part[i].shards[s])
                fs_close(m->part[i].shards[s]);
            free(m->part[i].shard_names[s]);
        }
    }
    memset(m, 0, sizeof(*m));
}
