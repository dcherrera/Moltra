/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_tt.h
 * @brief  Inkling 2 Mini on one p150, the MoE backend: every visit's router and experts run on the card
 *         (pn_tt_moe: NVFP4 L0-19 and MXFP8 L20-23 decoded on the core, sigmoid router); the rest of the graph
 *         is the CPU reference's own code (inkling2_forward.c) through the MoE backend hook: one graph for the
 *         oracle and the card. Per visit: upload the normed FFN input (bf16), route, gate/up pairs (T13 +
 *         softcapped SwiGLU on the card), the down input A = bf16(act x bf16(w T2)) staged on the host from
 *         the slot, the K-concat down, the bf16 sum read back. Experts from the release FTTW, one w13 + w2
 *         stack a layer.
 * @status New 2026-12-16 (the MoE; the dense matmuls with PN_IK_TT_DENSE). 2026-12-18: the head on the card
 *         (PN_IK_TT_HEAD). Decode only, one row.
 * @issues Every dense matmul but the head's is a host round trip (pn_tt_matvec); the MoE sum is read back.
 *         Attention and the small ops stay on the host.
 * @todo   None
 */
#ifndef PN_INKLING2_TT_H
#define PN_INKLING2_TT_H

#include "inkling2.h"

typedef struct pn_ik_tt pn_ik_tt;

/** pn_ik_tt_open flags. */
#define PN_IK_TT_DENSE 1u /**< also upload the dense BF16 weights and run every dense matmul (attention,
                           *   loop controllers, head) on the card: the resident `rtriad_bf16` triad with
                           *   PN_TT_BF16_RESIDENT=1, else one-shot dispatch */
#define PN_IK_TT_HEAD 2u  /**< with PN_IK_TT_DENSE: the head's logits stay on the card and an exact top-N runs
                           *   there (pn_tt_topk) when the model's head_topn asks; only the pairs cross */

/**
 * Open the card, place every layer's router (+ bias, T2, T13 side block) and expert stacks from the FTTW at
 * `fttw`, arm the MoE block and install it as `m`'s MoE backend. NULL on failure (stderr; nothing installed).
 * Members: PN_TT_MOE_CORE_LIST / PN_TT_MOE_CORES as pn_tt_moe_arm reads them. PN_IK_TT_DENSE: the dense load
 * (pn_tt_device_place_artifact, the MoE block's entries deferred) and the dense matmul backend (pn_tt_matvec,
 * the group's PN_TT_MATMUL_CORE_* members); the CPU runs any weight the artifact does not hold.
 */
pn_ik_tt *pn_ik_tt_open(pn_ik_model *m, const char *fttw, unsigned flags);

/**
 * This model's card defaults, each set only where the operator has not: streaming reads, 84 register windows, the
 * MoE's completion pull (PN_TT_MOE_PULL=1) and the pull on every eltwise / reduce split (PN_TT_GROUP_PULL=2).
 * pn_ik_tt_open calls it before the card opens. Not thread-safe (setenv).
 */
void pn_ik_tt_env_defaults(void);

/** Does the MoE bridge arm (gate/up -> scale -> down on the card)? With the card scale, unless PN_IK_TT_MOE_BRIDGE=0. */
int pn_ik_tt_moe_bridge_on(int card_scale);

/** Uninstall the backend from its model, retire the block, close the card. NULL is a no-op. */
void pn_ik_tt_close(pn_ik_tt *t);

/**
 * Every visit's attention, output gate and output projection on the card (pn_tt_ikattn.h: the biased, sinked
 * flash decode, one core a KV group), the K / V caches of all 48 visits in card DRAM for `ctx` positions. Needs
 * PN_IK_TT_DENSE and the card scale. The CPU still computes q, k, v (convs, clips, norms) and the post-attention
 * conv; only W_o's row comes back. One sequence at a time. `pre`: the `ikattn_pre` program instead, the convs,
 * clips, norms, K / V cache and history ring in its reader (IEEE fp32 in the reference's order); its whole visit is
 * installed by pn_ik_tt_projections. 0, or -1 (nothing installed).
 */
int pn_ik_tt_attention(pn_ik_tt *t, int ctx, int pre);

/**
 * With the attention on the card: every visit's loop controllers (gain / forget K-padded to the resident depth,
 * the gates by TANH_MUL / ONE_MINUS_TANH_MUL), attention norms and projections there too, and a loop visit's FFN
 * controller + norm as the MoE's input. The host keeps the depth mixes, the convs, clips, the attention's K / V
 * norm and the residual stream. 0, or -1 (nothing installed).
 */
int pn_ik_tt_projections(pn_ik_tt *t);

/**
 * With the whole visit on the card (pn_ik_tt_attention with pre, pn_ik_tt_projections): the residual stream there too
 * (pn_tt_ikres.h): the stream vectors, the block / bank lists, the post-attention conv and its residual add, the depth
 * mixes (attention, FFN with its norm, the loop messages, the head's with its norm): W_o's row no longer comes back.
 * mode 1: the MoE's output still comes down, its conv runs on the host and the sum is added on the card;
 * mode 2: its conv and add on the card too. Installs the model's token backend. 0, or -1.
 */
int pn_ik_tt_stream(pn_ik_tt *t, int mode);

/**
 * The shadow's card replays (inkling2_fwd_dump --shadow --replay): an ikres of its own with every layer's FFN query and
 * norm, the model's replay hooks installed (the FFN mix there at hi / lo or three pieces, the router there) and its MoE
 * backend removed, so the forward stays the CPU's. Needs pn_ik_tt_open without PN_IK_TT_DENSE and nothing else armed.
 * PN_IK_TT_REPLAY_RED=1 (red): each mix runs in the other form. 0, or -1.
 */
int pn_ik_tt_replay(pn_ik_tt *t);

/** The last token's whole logit row from the card (PN_IK_TT_HEAD), softcapped as pn_ik_step writes it:
 *  `n` = vocab floats. 0, or -1 (no head on the card). */
int pn_ik_tt_dense_row(pn_ik_tt *t, float *out, int n);

/** One line: visits run, host seconds by phase (link, card), the MoE block's own report. */
void pn_ik_tt_report(const pn_ik_tt *t, double tokens);

#endif /* PN_INKLING2_TT_H */
