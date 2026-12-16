/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_release_tiny.c
 * @brief  The tiny model in the release's own format (inkling2_release_tiny.h): a template GGUF
 *         (inkling2_tiny.c, release shape) and a release-named safetensors built from the same values.
 * @status New 2026-12-15 (Inkling 2 Mini on p150, plan 3.3).
 * @issues None
 * @todo   None
 */
#include "inkling2_release_tiny.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "safetensors/safetensors.h"
#include "inkling2_tiny.h"

#define REL "model.llm."

/** GGUF suffix -> release suffix of the BF16 matmuls (foundry ft_tt_release_names.c, inverted). */
static const char *const BF16_NAMES[][2] = {
    {"attn_q.weight", "attn.wq_du.weight"},          {"attn_k.weight", "attn.wk_dv.weight"},
    {"attn_v.weight", "attn.wv_dv.weight"},          {"attn_output.weight", "attn.wo_ud.weight"},
    {"attn_gate.weight", "attn.gate_attn.weight"},   {"attn_rel.weight", "attn.wr_du.weight"},
    {"attn_sink_proj.weight", "attn.attn_sink_proj.weight"},
    {"attn_k_conv_proj.weight", "attn.k_sconv.weight_proj"},
    {"attn_v_conv_proj.weight", "attn.v_sconv.weight_proj"}, {"ffn_gate_inp.weight", "mlp.gate.weight"},
    {"loop_q_ctrl_down.weight", "controllers.attn.down_weight"},
    {"loop_q_ctrl_forget.weight", "controllers.attn.forget_weight"},
    {"loop_q_ctrl_gain.weight", "controllers.attn.gain_weight"},
    {"loop_k_ctrl_down.weight", "controllers.k.down_weight"},
    {"loop_k_ctrl_forget.weight", "controllers.k.forget_weight"},
    {"loop_k_ctrl_gain.weight", "controllers.k.gain_weight"},
    {"loop_v_ctrl_down.weight", "controllers.v.down_weight"},
    {"loop_v_ctrl_forget.weight", "controllers.v.forget_weight"},
    {"loop_v_ctrl_gain.weight", "controllers.v.gain_weight"},
    {"loop_ffn_ctrl_down.weight", "controllers.mlp.down_weight"},
    {"loop_ffn_ctrl_forget.weight", "controllers.mlp.forget_weight"},
    {"loop_ffn_ctrl_gain.weight", "controllers.mlp.gain_weight"},
};

/** GGUF suffix -> release suffix of the small tensors the release GGUF writer checks (twins). */
static const char *const TWIN_NAMES[][2] = {
    {"attn_norm.weight", "attn_norm.weight"},           {"ffn_norm.weight", "mlp_norm.weight"},
    {"attn_q_inp_norm.weight", "q_input_norm.weight"}, {"attn_k_inp_norm.weight", "k_input_norm.weight"},
    {"attn_v_inp_norm.weight", "v_input_norm.weight"},
};

typedef struct {
    fs_writer *w;
    int failed;
} rel_ctx;

static void add(rel_ctx *c, const char *name, fs_dtype dtype, int64_t rows, int64_t cols, const float *values) {
    int64_t shape[2] = {rows, cols};
    const size_t n = (size_t)(rows * cols);

    if (dtype == FS_DTYPE_F32) {
        fs_writer_add_tensor(c->w, name, dtype, shape, cols == 1 ? 1 : 2, values);
        return;
    }
    uint16_t *bf = malloc(n * sizeof(uint16_t));
    if (!bf) {
        c->failed = 1;
        return;
    }
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &values[i], sizeof(bits));
        bf[i] = (uint16_t)(bits >> 16); /* exact: the release variant's values are bf16 */
    }
    fs_writer_add_tensor(c->w, name, FS_DTYPE_BF16, shape, cols == 1 ? 1 : 2, bf);
    free(bf);
}

/** inkling2_tiny_tensor_fn: write the release twin of each mapped template tensor. */
static void on_tensor(const char *name, uint32_t nd, const uint64_t ne[3], const float *values, void *user) {
    rel_ctx *c = user;
    char rel[192];
    unsigned layer;
    int used = 0;
    const int64_t rows = nd > 1 ? (int64_t)ne[1] : (int64_t)ne[0], cols = nd > 1 ? (int64_t)ne[0] : 1;

    if (!strcmp(name, "token_embd.weight") || !strcmp(name, "output.weight")) {
        add(c, name[0] == 't' ? REL "embed.weight" : REL "unembed.weight", FS_DTYPE_BF16, rows, cols, values);
        return;
    }
    if (!strcmp(name, "token_embd_norm.weight") || !strcmp(name, "output_norm.weight")) {
        add(c, name[0] == 't' ? REL "embed_norm.weight" : REL "norm.weight", FS_DTYPE_BF16, rows, 1, values);
        return;
    }
    if (!strcmp(name, "output_res_query.weight")) {
        add(c, REL "attn_res.output_query", FS_DTYPE_F32, rows, 1, values);
        return;
    }
    if (sscanf(name, "blk.%u.%n", &layer, &used) != 1 || used == 0)
        return;
    for (size_t i = 0; i < sizeof(BF16_NAMES) / sizeof(BF16_NAMES[0]); i++)
        if (!strcmp(name + used, BF16_NAMES[i][0])) {
            snprintf(rel, sizeof rel, REL "layers.%u.%s", layer, BF16_NAMES[i][1]);
            add(c, rel, FS_DTYPE_BF16, rows, cols, values);
            return;
        }
    for (size_t i = 0; i < sizeof(TWIN_NAMES) / sizeof(TWIN_NAMES[0]); i++)
        if (!strcmp(name + used, TWIN_NAMES[i][0])) {
            snprintf(rel, sizeof rel, REL "layers.%u.%s", layer, TWIN_NAMES[i][1]);
            add(c, rel, FS_DTYPE_BF16, rows, 1, values);
            return;
        }
    if (!strcmp(name + used, "exp_probs_b.bias"))
        snprintf(rel, sizeof rel, REL "layers.%u.mlp.gate.bias", layer);
    else if (!strcmp(name + used, "ffn_res_query.weight"))
        snprintf(rel, sizeof rel, REL "attn_res.mlp_queries.%u", layer);
    else if (!strcmp(name + used, "attn_res_query.weight"))
        snprintf(rel, sizeof rel, REL "attn_res.attn_queries.%u", layer - 1u);
    else
        return;
    add(c, rel, FS_DTYPE_F32, (int64_t)(ne[0] * (nd > 1 ? ne[1] : 1)), 1, values);
}

static uint64_t g_rng = 0x5DEECE66Dull;

static uint8_t rnd8(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint8_t)((g_rng * 0x2545F4914F6CDD1Dull) >> 56);
}

/** One expert stack of layer `il`: NVFP4 (codes, e4m3 scales 0x30..0x3f, amax, den) or MXFP8. */
static void add_experts(rel_ctx *c, int il, int w2, int nvfp4, int expert_ff) {
    const int64_t rows = w2 ? IK_N_EMBD : 2 * expert_ff, cols = w2 ? expert_ff : IK_N_EMBD;
    const int64_t wshape[3] = {IK_N_EXPERT, rows, nvfp4 ? cols / 2 : cols};
    const int64_t sshape[3] = {IK_N_EXPERT, rows, cols / (nvfp4 ? 16 : 32)};
    const size_t wn = (size_t)(wshape[0] * wshape[1] * wshape[2]), sn = (size_t)(sshape[0] * sshape[1] * sshape[2]);
    uint8_t *w = malloc(wn), *s = malloc(sn);
    char name[160], sub[192];

    if (!w || !s) {
        c->failed = 1;
        free(w);
        free(s);
        return;
    }
    for (size_t i = 0; i < wn; i++) /* MXFP8: e4m3 bytes 0x08..0x77 either sign (normal, no NaN), subnormals too */
        w[i] = nvfp4 ? rnd8() : (uint8_t)((rnd8() % 0x78u) | (rnd8() & 0x80u));
    for (size_t i = 0; i < sn; i++)
        s[i] = nvfp4 ? (uint8_t)(0x30u + rnd8() % 16u) : (uint8_t)(115u + rnd8() % 4u);
    snprintf(name, sizeof name, REL "layers.%d.mlp.experts.%s_weight", il, w2 ? "w2" : "w13");
    fs_writer_add_tensor(c->w, name, FS_DTYPE_U8, wshape, 3, w);
    snprintf(sub, sizeof sub, "%s_scale", name);
    fs_writer_add_tensor(c->w, sub, FS_DTYPE_U8, sshape, 3, s);
    if (nvfp4) {
        float amax[IK_N_EXPERT], den = 2688.0f;
        int64_t ex = IK_N_EXPERT, one = 1;

        for (int e = 0; e < IK_N_EXPERT; e++)
            amax[e] = 100.0f + 10.0f * (float)e; /* T ~ 0.04 */
        snprintf(sub, sizeof sub, "%s_amax", name);
        fs_writer_add_tensor(c->w, sub, FS_DTYPE_F32, &ex, 1, amax);
        snprintf(sub, sizeof sub, "%s_outer_scale_denominator", name);
        fs_writer_add_tensor(c->w, sub, FS_DTYPE_F32, &one, 1, &den);
    }
    free(w);
    free(s);
}

int inkling2_release_tiny_write(const char *template_gguf, const char *release_safetensors) {
    const inkling2_tiny_shape shape = INKLING2_TINY_RELEASE_SHAPE;
    rel_ctx c = {fs_writer_new(), 0};
    int ok;

    if (!c.w || inkling2_tiny_write_shape(template_gguf, 0, &shape, on_tensor, &c) != 0)
        c.failed = 1;
    for (int il = 0; il < IK_N_LAYER; il++)
        for (int w2 = 0; w2 < 2; w2++)
            add_experts(&c, il, w2, il < INKLING2_RELEASE_TINY_NVFP4_LAYERS, shape.expert_ff);
    ok = !c.failed && fs_writer_save(c.w, release_safetensors);
    fs_writer_free(c.w);
    return ok ? 0 : -1;
}
