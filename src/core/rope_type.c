/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   rope_type.c
 * @brief  The rope-type table (pn_arch_rope_type, engine.h): llama.cpp's llama_model_rope_type()
 *         for every architecture Moltra loads, so the CPU, CUDA, Metal and Tenstorrent forwards
 *         pair q/k the same way llama.cpp does for the same GGUF.
 *
 * @status Done.
 * @issues None
 * @todo   None
 *
 * llama.cpp (src/llama-model.cpp, llama_model_rope_type):
 *   NORM: llama, minicpm, mistral3 (and mixtral, which is GGUF arch "llama")
 *   NEOX: qwen, qwen2, qwen2moe, qwen3, qwen3moe, phi2, phi3, phimoe, gemma .. gemma4
 *   IMROPE: qwen35, qwen35moe, qwen4exp, qwen3tts; with text positions (every section at the same
 *           position) it is NEOX, which is what Moltra's forwards for these run
 *   NONE: rwkv6/rwkv7 (Inkling 2, not in llama.cpp, has no RoPE either)
 * A HF safetensors checkpoint is NEOX-ordered for all of these; pn_llama_load_safetensors permutes
 * q/k only where this table says NORM, so the table holds for those weights too.
 */
#include "engine.h"

pn_rope_type pn_arch_rope_type(pn_arch arch)
{
    switch (arch) {
    case PN_ARCH_LLAMA:       /* llama, minicpm */
    case PN_ARCH_MISTRAL:     /* mistral3 */
    case PN_ARCH_MIXTRAL:     /* GGUF arch "llama" with experts */
        return PN_ROPE_NORM;
#ifdef PN_ROPE_TYPE_RED   /* red proof only (test_llama_rope_pairing): qwen2 interleaved, the old behaviour */
    case PN_ARCH_QWEN2:
        return PN_ROPE_NORM;
#else
    case PN_ARCH_QWEN2:
#endif
    case PN_ARCH_QWEN3:
    case PN_ARCH_QWEN3_ASR:   /* its decoder is a qwen3 */
    case PN_ARCH_QWEN3_TTS:   /* imrope; its talker runs as a qwen3 */
    case PN_ARCH_PHI:         /* phi2, phi3 */
    case PN_ARCH_QWEN35MOE:   /* imrope */
    case PN_ARCH_BONSAI:      /* qwen35, imrope */
    case PN_ARCH_QWEN4EXP:    /* imrope */
        return PN_ROPE_NEOX;
    case PN_ARCH_INKLING2:    /* not in llama.cpp; no RoPE (a learned relative-position bias) */
    case PN_ARCH_RWKVX:
    case PN_ARCH_KOKORO:
    case PN_ARCH_ZIMAGE:
    case PN_ARCH_ACESTEP:
    case PN_ARCH_RIFE:
    case PN_ARCH_UNKNOWN:
        return PN_ROPE_NONE;
    }
    return PN_ROPE_NONE;
}
