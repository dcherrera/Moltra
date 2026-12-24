/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   acestep_dit.h
 * @brief  The ACE-Step 1.5 diffusion transformer (`decoder.*` of the `acestep-dit` GGUF) on the shared DiT op table:
 *         proj_in (Conv1d k 2 s 2 = a GEMM over frame pairs), the two timestep embeddings (t and t - r; turbo runs
 *         r = t, so time_embed_r(0) is computed once at load), 24 layers of AdaLN self-attention (bidirectional,
 *         alternating sliding +-128 / full, q/k RMSNorm, NEOX RoPE) + cross-attention on the packed condition (its
 *         K/V computed once per request) + AdaLN SwiGLU MLP, then norm_out and proj_out (ConvTranspose1d k 2 s 2).
 *
 * Latents are row-major [T][C], time-major. The DiT input is [T][192] = the context latents (128) then x_t (64) per
 * frame; the output is the velocity [T][64]. An odd T is padded with one zero frame and cropped back.
 *
 * Weights stay as the GGUF stores them (BF16, mapped); norms, biases and tables become f32. The CPU backend reads
 * weights and biases in host memory; a GPU backend uploads them (its loader's job).
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_ACESTEP_DIT_H
#define PN_ACESTEP_DIT_H

#include "../diffusion/pn_dit_ops.h"
#include "../formats/gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PN_ACE_DIT_MAX_LAYERS 32

typedef struct {
    pn_dit_weight q, k, v, o;
    pn_dit_buf *q_norm, *k_norm;  /* head_dim floats each */
} pn_ace_attn_w;

typedef struct {
    pn_dit_buf *sa_norm, *ca_norm, *mlp_norm;
    pn_ace_attn_w sa, ca;
    pn_dit_weight gate, up, down;
    float *sst;   /* scale_shift_table [6][hidden], host f32: shift, scale, gate, c_shift, c_scale, c_gate */
    int sliding;  /* 1: keys within +-window only */
} pn_ace_dit_layer;

typedef struct {
    pn_dit_weight lin1, lin2, proj;  /* 256 -> hidden, hidden -> hidden, hidden -> 6 * hidden (with biases) */
} pn_ace_temb_w;

typedef struct pn_ace_dit {
    const pn_dit_ops *ops;
    int hidden, inter, heads, kv_heads, head_dim, layers, in_ch, out_ch, patch, window, enc_dim;
    float eps, rope_theta;
    pn_ace_temb_w te_t, te_r;
    pn_dit_weight proj_in, proj_out, cond_emb;
    pn_dit_buf *norm_out;
    float *out_sst;            /* [2][hidden] host: shift, scale */
    float *temb_r, *tproj_r;   /* time_embed_r(0): [hidden], [6][hidden] host */
    pn_ace_dit_layer layer[PN_ACE_DIT_MAX_LAYERS];
    /* owned memory */
    pn_dit_buf *bufs[16 * PN_ACE_DIT_MAX_LAYERS + 32];
    int n_bufs;
    float *host[4 * PN_ACE_DIT_MAX_LAYERS + 32];
    int n_host;
} pn_ace_dit;

/**
 * Load the DiT from an opened `acestep-dit` GGUF (plain, or a coded one already acquired) onto `ops`. The GGUF must
 * stay open while the model is used (weights point into it). 0, or -1 with a stderr line naming the bad tensor / key.
 */
int pn_ace_dit_load(pn_ace_dit *m, pn_gguf_file *f, const pn_dit_ops *ops);
void pn_ace_dit_free(pn_ace_dit *m);

/** The condition of one request: condition_embedder(enc) and every layer's cross-attention K (k-normed) and V. */
typedef struct {
    int rows;
    pn_dit_buf *enc;  /* condition_embedder(enc) [rows][hidden] */
    pn_dit_buf *k[PN_ACE_DIT_MAX_LAYERS], *v[PN_ACE_DIT_MAX_LAYERS];
} pn_ace_dit_cond;

/** Build the condition from the packed encoder states enc[rows][enc_dim] (host). 0 or -1. */
int pn_ace_dit_cond_build(const pn_ace_dit *m, const float *enc, int rows, pn_ace_dit_cond *c);
void pn_ace_dit_cond_free(const pn_ace_dit *m, pn_ace_dit_cond *c);

/** A named intermediate (the C reference's stage names): data is rows x cols, row-major, host. */
typedef void (*pn_ace_dit_dump_fn)(const char *name, const float *data, int rows, int cols, void *user);

/** Per-length scratch (activations, RoPE tables) for T latent frames; reused across steps. */
typedef struct {
    int T, S;
    pn_dit_buf *h, *n, *q, *k, *v, *att, *o, *g, *u, *cos_t, *sin_t, *xin, *out, *vec[4];
    float *host_in, *host_out, *adaln;  /* [S][patch * in_ch], [S][patch * out_ch], [layers][6][hidden] */
} pn_ace_dit_run;

int pn_ace_dit_run_init(const pn_ace_dit *m, int T, pn_ace_dit_run *r);
void pn_ace_dit_run_free(const pn_ace_dit *m, pn_ace_dit_run *r);

/**
 * The velocity at timestep t: x_in[T][in_ch] (context then x_t per frame) -> v[T][out_ch], all host. `dump` (may be
 * NULL) receives the stage tensors. 0 or -1.
 *
 * Thread-safe: no (the run scratch). Reentrant: yes with separate runs. Signal-safe: no
 */
int pn_ace_dit_forward(const pn_ace_dit *m, const pn_ace_dit_cond *c, pn_ace_dit_run *r, const float *x_in, float t,
                       float *v, pn_ace_dit_dump_fn dump, void *user);

/** Host time embedding (both branches through the backend): temb[hidden], tproj[6][hidden] for timestep t. 0/-1. */
int pn_ace_dit_time(const pn_ace_dit *m, const pn_ace_temb_w *w, float t, float *temb, float *tproj);

#ifdef __cplusplus
}
#endif

#endif /* PN_ACESTEP_DIT_H */
