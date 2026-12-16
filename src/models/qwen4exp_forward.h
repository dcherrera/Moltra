/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_forward.h
 * @brief  Qwen4 CPU reference forward: one sequence; one-token steps and layer-major prefill.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifndef PN_QWEN4EXP_FORWARD_H
#define PN_QWEN4EXP_FORWARD_H

#include "qwen4exp.h"
#include "qwen4exp_oracle.h"
#include "qwen4exp_snapshot.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque per-sequence state: GDN / QSA / PLE states, MoE views, scratch. */
typedef struct pn_qwen4exp_session pn_qwen4exp_session;

/** Activation numerics of a session. */
typedef enum {
    PN_QWEN4EXP_NUMERICS_FP32 = 0,      /* fp32 activations: the K80 kernels' reference (G3) */
    PN_QWEN4EXP_NUMERICS_GGML_CPU = 1,  /* oracle mode: llama.cpp's CPU rounding (G0, G1) */
} pn_qwen4exp_numerics;

/**
 * New sequence for up to cap tokens.
 *
 * @return  Session (free with pn_qwen4exp_session_free), or NULL (stderr)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_session *pn_qwen4exp_session_new(const pn_qwen4exp_model *m, int cap);

/**
 * New sequence with the given numerics (pn_qwen4exp_session_new is FP32).
 *
 * @return  Session, or NULL (stderr; oracle mode also refuses a process that flushes
 *          subnormals)
 *
 * Thread-safe: yes. Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_session *pn_qwen4exp_session_new_ex(const pn_qwen4exp_model *m, int cap,
                                                pn_qwen4exp_numerics numerics);

/**
 * Indexer key precision of an FP32 session: on = 1 rounds raw and pooled indexer keys to f16 as
 * they are stored (llama.cpp's cache type; the K80 runner's idx_f16 = 1), 0 keeps them fp32.
 * Past the indexer budget the scores pick the attended blocks, so the K80 matches this session
 * only when both use the same setting. Call before the first step.
 *
 * @return  0, or -1 on an oracle-mode session or one that has already stepped
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_session_set_idx_f16(pn_qwen4exp_session *s, int on);

/** Tokens the sequence holds (the next step's position), or -1 for NULL. */
int pn_qwen4exp_session_pos(const pn_qwen4exp_session *s);

/** The layout key its snapshots carry (qwen4exp_snapshot.h). */
uint64_t pn_qwen4exp_session_layout(const pn_qwen4exp_session *s);

/**
 * Snapshot the sequence at its current position (qwen4exp_snapshot.h): a RECURRENT checkpoint
 * or a FULL image. Oracle-mode sessions are refused.
 *
 * @return  The snapshot (pn_qwen4exp_snap_free), or NULL (OOM, oracle mode)
 *
 * Thread-safe: no (reads the session). Reentrant: yes. Signal-safe: no
 */
pn_qwen4exp_snap *pn_qwen4exp_session_snapshot(const pn_qwen4exp_session *s,
                                               pn_qwen4exp_snap_kind kind);

/**
 * Put a snapshot back: a checkpoint at p needs a sequence holding at least p tokens (rows
 * [0, p) stay, the recurrent state is restored, the position drops to p); a FULL image needs
 * p <= cap and replaces everything. Steps from there match the steps of the original sequence
 * from p, bit for bit.
 *
 * @return  0, or -1 (stderr: another layout, a checkpoint past the sequence, bad segments;
 *          after bad segments the sequence must be reset)
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_session_restore(pn_qwen4exp_session *s, const pn_qwen4exp_snap *snap);

/**
 * KV cache format of an FP32 session (pn_qwen4exp_kv_type): K and V rows are rounded as an f16
 * or Q8_0 cache stores them (pn_qwen4exp_kv_round_row), the values the K80 forward reads with
 * the same opts.kv_type. fp32 (the default) keeps them as computed. Call before the first step.
 *
 * @return  0, or -1 on an oracle-mode session, one that has already stepped, or a bad type
 *
 * Thread-safe: no. Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_session_set_kv_type(pn_qwen4exp_session *s, int kv_type);

/** Free a session. NULL-safe. */
void pn_qwen4exp_session_free(pn_qwen4exp_session *s);

/**
 * Run one token (spec §2.3 layer loop): streams <- embed(t); per layer [PLE] HC_attn ->
 * GDN or QSA -> combine, HC_ffn -> MoE -> combine; head mixer -> lm_head.
 *
 * @param logits  out [n_vocab] or NULL
 * @param h       out [hc * n_embd] or NULL: the residual before the head mixer (MTP input)
 * @return        0, or -1 (stderr) when the session is full or a block fails
 *
 * Thread-safe: no (session, pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_session_step(pn_qwen4exp_session *s, uint32_t token, float *logits, float *h);

/**
 * Run n tokens at the next positions (prefill), layer-major: each layer takes the n tokens in
 * order before the next layer starts (the K80 prefill's order). The state and the outputs are
 * those of n pn_qwen4exp_session_step calls, bit for bit. An oracle-mode session runs steps.
 *
 * @param logits  out [n_vocab] of the last token, or NULL
 * @param h       out [n][hc * n_embd] or NULL: each token's residual before the head mixer
 * @return        0, or -1 (stderr) when the tokens do not fit, one is out of range or a block
 *                fails
 *
 * Thread-safe: no (session, pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_session_prefill(pn_qwen4exp_session *s, const uint32_t *tokens, int n,
                                float *logits, float *h);

/**
 * Layer il's MoE alone on n inputs x [n][n_embd] -> out [n][n_embd] (a test probe).
 *
 * @return  0, or -1 on failure
 *
 * Thread-safe: no (pn_qmv). Reentrant: no. Signal-safe: no
 */
int pn_qwen4exp_session_moe_probe(const pn_qwen4exp_model *m, int il, const float *x, int n,
                                  float *out);

/** The residual X [hc][n_embd] after trunk layer il of the last step, or NULL. */
const float *pn_qwen4exp_session_layer_out(const pn_qwen4exp_session *s, int il);

/** Layer il's QSA state (K / V values as the cache rounds them: k / v, Q4's body kq / vq), or
 * NULL for a GDN layer or an oracle-mode session. A test probe. */
const pn_qwen4exp_qsa_state *pn_qwen4exp_session_qsa(const pn_qwen4exp_session *s, int il);

/** The oracle-mode state of a GGML_CPU session (to set its tap), or NULL for FP32. */
pn_qwen4exp_oracle *pn_qwen4exp_session_oracle(pn_qwen4exp_session *s);

#ifdef __cplusplus
}
#endif

#endif /* PN_QWEN4EXP_FORWARD_H */
