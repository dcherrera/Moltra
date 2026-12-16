/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_convert_internal.h
 * @brief  Shared state of the Qwen4 converter: HF config, shard index, output plan.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_CONVERT_INTERNAL_H
#define PN_QWEN4EXP_CONVERT_INTERNAL_H

#include <stdint.h>

#include "safetensors/safetensors.h"
#include "tt/convert/ft_gguf_write.h"

#include "../formats/gguf.h"
#include "qwen4exp_convert.h"

#define Q4C_MAX_LAYERS 96
#define Q4C_MAX_SRC    3

/** The text config (config.json text_config) and generation defaults. */
typedef struct {
    int n_layer, n_embd, n_head, n_head_kv, head_dim, rope_dim, ctx;
    int n_expert, n_expert_used, expert_ff, shared_ff;
    int lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel, interval;
    int hc_count, hc_lowrank, idx_heads, idx_dim, idx_budget, idx_ratio;
    int ngram, heads_per_ngram, ple_conv, ple_layer, split_parts;
    int vocab, mtp_layers, image_token, eos;
    int rope_sections[3];
    float rope_theta, eps;
    uint8_t is_linear[Q4C_MAX_LAYERS];
    int gen_top_k;
    float gen_top_p, gen_temp;
} q4c_config;

/** The checkpoint: config + every shard mmapped + the tensor -> shard map. */
typedef struct {
    q4c_config cfg;
    char dir[1024];
    fs_file **shards;
    char **shard_names;
    int n_shards;
    char **names;       /* weight_map keys */
    int *shard_of;      /* weight_map values (shard index) */
    int n_names;
} q4c_model;

int q4c_model_open(q4c_model *m, const char *dir);
void q4c_model_close(q4c_model *m);

/** A source tensor: its data (BF16 / F32 / I64) and shape, or NULL info (stderr). */
const void *q4c_tensor(const q4c_model *m, const char *name, fs_tensor_info **info);

/** Read a whole file under the model dir (NUL-terminated, caller frees), or NULL. */
char *q4c_read_file(const q4c_model *m, const char *rel, long *len);

/** How an output row is assembled from the sources. */
typedef enum {
    Q4C_ROWS,       /* concat of sources by rows (merges, plain copies, 3-D experts) */
    Q4C_SPLIT,      /* rows [r0, r0 + rows) of source 0 (indexer q / k) */
    Q4C_GATE_UP,    /* half `part` of every expert of gate_up_proj [E, 2ff, n] */
    Q4C_COLS,       /* concat of sources by columns (eh_proj = [fc_e | fc_h]) */
    Q4C_ENGRAM,     /* the n-gram shards stacked by index */
} q4c_kind;

/** Row / value transforms applied after assembly. */
enum {
    Q4C_PLUS1    = 1,   /* zero-centred gamma: + 1 */
    Q4C_NEGEXP   = 2,   /* A_log -> -exp(A_log) */
    Q4C_VROWS    = 4,   /* GDN V-head reorder of rows [vrow0, ...) with head dim vhd */
    Q4C_VCOLS    = 8,   /* GDN V-head reorder of columns (out_proj) */
};

/** One output tensor and its recipe. */
typedef struct {
    char name[96];
    uint32_t n_dims;
    uint64_t dims[4];       /* GGUF order */
    pn_gguf_quant type;
    q4c_kind kind;
    int n_src;
    char src[Q4C_MAX_SRC][128];
    uint64_t r0;            /* Q4C_SPLIT first row */
    int part;               /* Q4C_GATE_UP: 0 gate, 1 up */
    int flags;
    uint64_t vrow0;         /* Q4C_VROWS: first reordered row of the (merged) tensor */
    uint64_t vrow1;         /* Q4C_VROWS: end of the reordered range */
    int vhd;                /* V-head dim of the reordered range (128 or 1) */
    int is_engram;
} q4c_out;

/** The output plan of one file. */
typedef struct {
    q4c_out *t;
    int n, cap;
} q4c_plan;

int q4c_plan_trunk(const q4c_model *m, pn_q4conv_mode mode, int with_engram, q4c_plan *p);
int q4c_plan_engram(const q4c_model *m, pn_q4conv_mode mode, q4c_plan *p);
int q4c_plan_mtp(const q4c_model *m, pn_q4conv_mode mode, q4c_plan *p);
void q4c_plan_free(q4c_plan *p);

/** Rows [row0, row0 + n) of output t, as F32 into buf (n * dims[0] floats). 0 or -1. */
int q4c_produce_rows(const q4c_model *m, const q4c_out *t, uint64_t row0, uint64_t n, float *buf);

/** Metadata of a file: kind 0 trunk, 1 engram shard (split keys only), 2 MTP. 0 or -1. */
int q4c_metadata(const q4c_model *m, pn_q4conv_mode mode, int kind, ft_gguf_kv_buffer *kv);

#endif /* PN_QWEN4EXP_CONVERT_INTERNAL_H */
