/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file qwen35moe_tt_decode_defaults.h
 * @brief The fastest EXACT decode settings, per model: which TT decode knobs default on for a
 *        qwen35-family load.
 *
 * @status Added 2026-11-20 (Qwen3.8-27B decode defaults).
 * @issues None
 * @todo None
 *
 * Only the Qwen3.8-27B shape (dense SwiGLU FFN, 64 layers, n_embd 5120) gets a non-default
 * value; every other model (Ornith, Bonsai, Qwen3.6) keeps today's. Each knob's environment
 * variable still wins when set, so `PN_TT_FUSE_RESADD=0` / `PN_TT_DISPATCH_FROM=4` restore
 * the old path on Qwen3.8 too.
 *
 *   S3a  `PN_TT_FUSE_RESADD`    residual add folded into out-proj / down     Qwen3.8: 1
 *   H2   `PN_TT_DISPATCH_FROM`  puller learns from forwards 2-3, not 4-5     Qwen3.8: 2
 *   G2a  `PN_TT_GDN_WIDEN_FOLD` CONV widens the bf16 projection in its reader Qwen3.8: 1 up to
 *                               one draft (k3: its reader widen costs a 4-row verify pass more
 *                               than the render_widen it drops, -1.4%)
 *   A    `PN_TT_ATTN_OVERLAP`   attention block's independent ops in one window Qwen3.8: 1
 *   Gs   `PN_TT_GDN_EARLY_CONV` GDN CONV issued right after the qkv projection    Qwen3.8: 1 plain
 *                               decode only (no gain on a verify pass: k1 0%, k3 +0.03%)
 *   Gb   `PN_TT_GDN_STATE_HOME` plain-decode GDN state in bank-spread slices      Qwen3.8: 1 plain
 *                               decode only (a speculative load holds the state home: k1 0%,
 *                               k3 -0.13%)
 *
 * Each is bit-identical (md5 + full logits at 2.9k / 28k, plain and k1; S3a/H2 phase 2-3,
 * G2a, A, G-sched and Gb phase 3).
 * The load's speculative depth (`PN_TT_SPEC` drafts a step, 3 when unset) gates the knobs that
 * only pay on narrow decode passes.
 * No device: arithmetic over a shape and a depth, tested on any host
 * (`tests/test_tt_q38_decode_defaults.c`).
 */
#ifndef QWEN35MOE_TT_DECODE_DEFAULTS_H
#define QWEN35MOE_TT_DECODE_DEFAULTS_H

#include <stdbool.h>

/** The parts of a qwen35 config the choice reads (pn_qwen35moe_config). */
typedef struct {
    int dense_ffn;   /* 1 = dense SwiGLU FFN */
    int n_expert;    /* routed experts (0 dense) */
    int n_layer;
    int n_embd;
} pn_qwen35_tt_model_shape;

/** The decode knobs' defaults for one load. */
typedef struct {
    bool fuse_resadd;        /* S3a default (`PN_TT_FUSE_RESADD`) */
    long dispatch_from;      /* H default (`PN_TT_DISPATCH_FROM`): first learning forward */
    bool gdn_widen_fold;     /* G2a default (`PN_TT_GDN_WIDEN_FOLD`) */
    bool attn_overlap;       /* A default (`PN_TT_ATTN_OVERLAP`) */
    bool gdn_early_conv;     /* G-sched default (`PN_TT_GDN_EARLY_CONV`) */
    bool gdn_state_home;     /* Gb default (`PN_TT_GDN_STATE_HOME`) */
} pn_qwen35_tt_decode_defaults;

/** The puller's learning forward before phase 3 (every model but Qwen3.8). */
#define PN_QWEN35_TT_DISPATCH_FROM_BASE 4L
/** Qwen3.8's: forwards 2-3 (the H slide re-learns past the prefill-tail token). */
#define PN_QWEN35_TT_DISPATCH_FROM_Q38 2L

/**
 * True for the Qwen3.8-27B shape: dense FFN, no experts, 64 layers, n_embd 5120.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
bool pn_qwen35_tt_is_qwen38_27b(const pn_qwen35_tt_model_shape *shape);

/** The engine's speculative depth when `PN_TT_SPEC` is unset (engine.c). */
#define PN_QWEN35_TT_SPEC_DRAFTS_DEFAULT 3

/**
 * The load's drafts a step from `PN_TT_SPEC`'s value (NULL or empty: the engine's default 3),
 * clamped to 0..15 as the engine clamps it.
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
int pn_qwen35_tt_spec_drafts_from(const char *spec_env);

/**
 * The decode defaults for `shape` at `spec_drafts` drafts a step: Qwen3.8's fastest exact set
 * for that depth, else today's (S3a off, learning from forward 4, render_widen, the serial
 * attention block).
 *
 * Thread-safe: yes    Reentrant: yes    Signal-safe: yes
 */
pn_qwen35_tt_decode_defaults pn_qwen35_tt_decode_defaults_for(const pn_qwen35_tt_model_shape *shape,
                                                              int spec_drafts);

#endif /* QWEN35MOE_TT_DECODE_DEFAULTS_H */
