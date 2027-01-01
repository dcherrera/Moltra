/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file   llama_cuda_prof.h
 * @brief  Where a pass's die time goes, op by op (PN_CUDA_OP_PROF=1; off by default). Each mark syncs the die and
 *         adds the wall time since the last mark to one category, so the split is exact per op (the syncs cost
 *         a launch's latency each: the profiled pass runs slower than a plain one). Diagnostics only: the kernels,
 *         their order and their bits are the same on or off.
 * @status Done.
 * @issues None
 * @todo   None
 */
#ifndef PN_LLAMA_CUDA_PROF_H
#define PN_LLAMA_CUDA_PROF_H

#ifdef __cplusplus
extern "C" {
#endif

enum {
    PF_STAGE,     /* prompt rows staged on the host and uploaded */
    PF_NORM,      /* RMSNorms (attn, ffn, final) */
    PF_QKV,       /* q / k / v projections */
    PF_QKROPE,    /* q / k RMSNorm + RoPE */
    PF_KVAPP,     /* KV append */
    PF_ATTN,      /* prefill attention */
    PF_O,         /* o projection */
    PF_ADD,       /* residual adds */
    PF_GATEUP,    /* gate + up projections */
    PF_SILU,      /* SwiGLU */
    PF_DOWN,      /* down projection */
    PF_HEAD,      /* LM head rows: copies, GEMM / matvec, top-1, downloads */
    PF_ENC_STEM,  /* encoder: the conv stem (im2col, GEMMs, bias + GELU) */
    PF_ENC_GEMM,  /* encoder: the linear layers */
    PF_ENC_ATTN,  /* encoder: windowed attention */
    PF_ENC_OTHER, /* encoder: LayerNorm, GELU, adds, position table, uploads / downloads */
    PF_STEP_MV,   /* decode step (profiled runs take it without its graph): the layers' matvecs */
    PF_STEP_ATTN, /* decode step: q/k norm + RoPE, KV append, flash decode */
    PF_STEP_OTHER,/* decode step: norms, adds, SwiGLU */
    PF_STEP_HEAD, /* decode step: the final norm + LM head matvec */
    PF_N
};

/** 1 when PN_CUDA_OP_PROF is set (read once). Thread-safe: yes. */
int pn_cuda_prof_on(void);

/** Start timing on the die `ctx` (an fc_cuda_ctx *): sync, remember now. No-op when off. */
void pn_cuda_prof_begin(void *ctx);

/** Sync `ctx` and add the time since the last mark (or begin) to category `cat`. No-op when off. */
void pn_cuda_prof_mark(void *ctx, int cat);

/** The totals since the last take (ms and marks per category) into ms[PF_N] / n[PF_N], then zeroed. */
void pn_cuda_prof_take(double *ms, long *n);

/** One line "stage 1.0/2 norm ..." of ms[] / n[] into buf (cap bytes). Thread-safe: yes. */
void pn_cuda_prof_format(const double *ms, const long *n, char *buf, int cap);

#ifdef __cplusplus
}
#endif

#endif /* PN_LLAMA_CUDA_PROF_H */
