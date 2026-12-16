/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_tt.h
 * @brief  Inkling 2 Mini on one p150, first full forward (Nex-n2 inkling2_p150 plan 3.11, stage A): every visit's
 *         router and experts run on the card (pn_tt_moe: NVFP4 L0-19 and MXFP8 L20-23 decoded on the core,
 *         sigmoid router); the rest of the graph is the CPU reference's own code (inkling2_forward.c), through
 *         the model's MoE backend hook. One graph for the oracle and the card by construction.
 * Per visit: upload the normed FFN input (bf16), route, gate/up pairs (T13 + softcapped SwiGLU on the card),
 * the down input A = bf16(act x bf16(w T2)) staged on the host from the slot, the K-concat down, the bf16 sum
 * read back. Experts placed from the release FTTW (`.fttw`, plan 3.2), one combined w13 + w2 stack a layer.
 * @status New 2026-12-16 (plan 3.11 stage A; stage B, the dense matmuls, with PN_IK_TT_DENSE). Decode only, one
 *         row.
 * @issues The scale multiply and the down input cross the link (act down, A up): the card's pn_tt_mul over the
 *         scale strip removes it (later). Every dense matmul is a host round trip (pn_tt_matvec). Attention and
 *         the small ops stay on the host (3.5-3.10).
 * @todo   None
 */
#ifndef PN_INKLING2_TT_H
#define PN_INKLING2_TT_H

#include "inkling2.h"

typedef struct pn_ik_tt pn_ik_tt;

/** pn_ik_tt_open flags. */
#define PN_IK_TT_DENSE 1u /**< stage B: also upload the dense BF16 weights and run every dense matmul (attention,
                           *   loop controllers, head) on the resident `rtriad_bf16` triad (plan 1.4) */

/**
 * Open the card, place every layer's router (+ bias, T2, T13 side block) and expert stacks from the FTTW at
 * `fttw`, arm the MoE block and install it as `m`'s MoE backend. NULL on failure (stderr; nothing installed).
 * Members: PN_TT_MOE_CORE_LIST / PN_TT_MOE_CORES as pn_tt_moe_arm reads them. PN_IK_TT_DENSE: the dense load
 * (pn_tt_device_place_artifact, the MoE block's entries deferred) and the dense matmul backend (pn_tt_matvec,
 * the group's PN_TT_MATMUL_CORE_* members); the CPU runs any weight the artifact does not hold.
 */
pn_ik_tt *pn_ik_tt_open(pn_ik_model *m, const char *fttw, unsigned flags);

/** Uninstall the backend from its model, retire the block, close the card. NULL is a no-op. */
void pn_ik_tt_close(pn_ik_tt *t);

/** One line: visits run, host seconds by phase (link, card), the MoE block's own report. */
void pn_ik_tt_report(const pn_ik_tt *t, double tokens);

#endif /* PN_INKLING2_TT_H */
