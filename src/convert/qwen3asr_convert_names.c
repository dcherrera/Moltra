/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen3asr_convert_names.c
 * @brief  Output tensor names: the text decoder in llama.cpp names (token_embd, blk.N.attn_q, ..., output_norm,
 *         output) so the dense Qwen3 loader takes it unchanged; the audio tower keeps its Hugging Face names.
 *         Input names have the `thinker.` prefix already removed.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen3asr_convert_internal.h"

static const char *const LAYER_MAP[][2] = {
    { "input_layernorm.weight", "attn_norm.weight" },        { "self_attn.q_proj.weight", "attn_q.weight" },
    { "self_attn.k_proj.weight", "attn_k.weight" },          { "self_attn.v_proj.weight", "attn_v.weight" },
    { "self_attn.o_proj.weight", "attn_output.weight" },     { "self_attn.q_norm.weight", "attn_q_norm.weight" },
    { "self_attn.k_norm.weight", "attn_k_norm.weight" },     { "post_attention_layernorm.weight", "ffn_norm.weight" },
    { "mlp.gate_proj.weight", "ffn_gate.weight" },           { "mlp.up_proj.weight", "ffn_up.weight" },
    { "mlp.down_proj.weight", "ffn_down.weight" },
};

int q3a_gguf_name(const char *bare, char *out, size_t cap)
{
    if (strcmp(bare, "model.embed_tokens.weight") == 0)
        return snprintf(out, cap, "token_embd.weight") < (int)cap ? 0 : -1;
    if (strcmp(bare, "model.norm.weight") == 0)
        return snprintf(out, cap, "output_norm.weight") < (int)cap ? 0 : -1;
    if (strcmp(bare, "lm_head.weight") == 0)
        return snprintf(out, cap, "output.weight") < (int)cap ? 0 : -1;
    if (strncmp(bare, "model.layers.", 13) == 0) {
        char *end = NULL;
        long layer = strtol(bare + 13, &end, 10);
        if (end == bare + 13 || *end != '.')
            return -1;
        for (size_t k = 0; k < sizeof(LAYER_MAP) / sizeof(LAYER_MAP[0]); k++)
            if (strcmp(end + 1, LAYER_MAP[k][0]) == 0)
                return snprintf(out, cap, "blk.%ld.%s", layer, LAYER_MAP[k][1]) < (int)cap ? 0 : -1;
        return -1;
    }
    return snprintf(out, cap, "%s", bare) < (int)cap ? 0 : -1;   /* audio_tower.* */
}
