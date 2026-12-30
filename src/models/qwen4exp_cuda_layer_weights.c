/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_layer_weights.c
 * @brief  Qwen4 K80 forward: a rank's GDN, QSA and MoE weights (its heads and output rows).
 *
 * With n_rank = 1 every run covers the whole tensor. Otherwise rank p takes its share g->loc[p]:
 *  - GDN: k-heads [nk0, nk0 + nk) and the v-heads that read them (v-head r nk + kh, the
 *    qwen35moe GQA order), their qkv / z / beta / alpha / conv / dt / a rows, and output rows
 *    [out0, out0 + out) of ssm_out;
 *  - QSA, on the ranks that hold the layer (pn_q4c_qsa_slot q): query heads [q nh, (q + 1) nh)
 *    (rows [q | gate] per head) and KV heads [q nkv, ...) of g->qloc, o_proj output rows as
 *    above; the indexer whole (one key head);
 *  - MoE: the router whole; each expert's and the shared expert's gate / up rows
 *    [ff0, ff0 + ff) and down output rows [out0, ...).
 * A merged tensor (attn_qkv_gate, ssm_beta_alpha, attn_qkv, ffn_gate_up_exps) is read by its
 * row offsets. With g->tp_ar the output projections (ssm_out, attn_output) and the down
 * projections (experts, shared expert) take every output row and the rank's input columns
 * instead (the columns of its v-heads / query heads / ff rows, in its core / hid order).
 *
 * @status None
 * @issues None
 * @todo   None
 */
#ifdef USE_CUDA

#include "qwen4exp_cuda_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pn_qwen4exp_cuda pn_q4c;

/* Rows [first, first + n) after base. */
static pn_q4c_runs one_run(uint64_t base, uint64_t first, uint64_t n) {
    pn_q4c_runs r = { 0 };
    pn_q4c_runs_add(&r, base + first, n);
    return r;
}

/* tp_ar: the columns cols of t, rows rows, as a matvec weight. */
static int cols_weight(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, const pn_q4c_runs *cols,
                       const pn_q4c_runs *rows, pn_q4c_weight *w, const char *what) {
    pn_qwen4exp_tensor c;
    if (pn_q4c_tensor_cols(t, cols, &c, what) != 0)
        return -1;
    const int rc = pn_q4c_weight_runs(ctx, &c, rows, w, what);
    free((void *)c.data);
    return rc;
}

/* The rank's v-heads, per_head rows each, after base: v-head r * nk + nk0 + kh. */
static pn_q4c_runs vhead_runs(const pn_q4c *g, uint64_t base, int p, uint64_t per_head) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int nk = hp->ssm_n_group, nkl = g->loc[p].nk, k0 = g->loc[p].nk0, rr = hp->ssm_dt_rank / nk;
    pn_q4c_runs r = { 0 };
    for (int i = 0; i < rr; i++)
        pn_q4c_runs_add(&r, base + (uint64_t)(i * nk + k0) * per_head, (uint64_t)nkl * per_head);
    return r;
}

/* The rank's conv channels (= qkv rows) after base: its q rows, k rows, then v-heads. */
static pn_q4c_runs conv_runs(const pn_q4c *g, uint64_t base, int p) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const uint64_t S = (uint64_t)hp->ssm_state, nk = (uint64_t)hp->ssm_n_group;
    const uint64_t kl = (uint64_t)g->loc[p].nk * S, k0 = (uint64_t)g->loc[p].nk0 * S;
    pn_q4c_runs r = { 0 };
    pn_q4c_runs_add(&r, base + k0, kl);
    pn_q4c_runs_add(&r, base + nk * S + k0, kl);
    const pn_q4c_runs v = vhead_runs(g, base + 2 * nk * S, p, S);
    for (int i = 0; i < v.n; i++)
        pn_q4c_runs_add(&r, v.r0[i], v.len[i]);
    return r;
}

int pn_q4c_gdn_upload(const pn_q4c *g, fc_cuda_ctx *ctx, int p, int il, pn_q4c_gdn *d) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_qwen4exp_layer *l = pn_qwen4exp_block(g->m, il);
    const uint64_t conv = (uint64_t)(2 * hp->ssm_state * hp->ssm_n_group + hp->ssm_inner);
    const uint64_t dt = (uint64_t)hp->ssm_dt_rank, S = (uint64_t)hp->ssm_state;
    const int mq = l->attn_qkv_gate.data != NULL, mb = l->ssm_beta_alpha.data != NULL;
    const pn_qwen4exp_tensor *tq = mq ? &l->attn_qkv_gate : &l->attn_qkv;
    const pn_qwen4exp_tensor *tz = mq ? &l->attn_qkv_gate : &l->attn_gate;
    const pn_qwen4exp_tensor *tb = mb ? &l->ssm_beta_alpha : &l->ssm_beta;
    const pn_qwen4exp_tensor *ta = mb ? &l->ssm_beta_alpha : &l->ssm_alpha;
    const pn_q4c_runs rq = conv_runs(g, 0, p), rz = vhead_runs(g, mq ? conv : 0, p, S);
    const pn_q4c_runs rb = vhead_runs(g, 0, p, 1), ra = vhead_runs(g, mb ? dt : 0, p, 1);
    const pn_q4c_runs ro = one_run(0, (uint64_t)g->loc[p].out0, (uint64_t)g->loc[p].out), rn = one_run(0, 0, S);
    const pn_q4c_runs re = one_run(0, 0, (uint64_t)hp->n_embd), rc = vhead_runs(g, 0, p, S);
    if (pn_q4c_weight_runs(ctx, tq, &rq, &d->qkv, "attn_qkv") || pn_q4c_weight_runs(ctx, tz, &rz, &d->z, "attn_gate") ||
        pn_q4c_weight_runs(ctx, tb, &rb, &d->beta, "ssm_beta") ||
        pn_q4c_weight_runs(ctx, ta, &ra, &d->alpha, "ssm_alpha") ||
        (g->tp_ar ? cols_weight(ctx, &l->ssm_out, &rc, &re, &d->out, "ssm_out")
                  : pn_q4c_weight_runs(ctx, &l->ssm_out, &ro, &d->out, "ssm_out")))
        return -1;
    d->conv1d = pn_q4c_f32_runs(ctx, &l->ssm_conv1d, &rq, "ssm_conv1d");
    d->dt = pn_q4c_f32_runs(ctx, &l->ssm_dt, &rb, "ssm_dt");
    d->a = pn_q4c_f32_runs(ctx, &l->ssm_a, &rb, "ssm_a");
    d->norm = pn_q4c_f32_runs(ctx, &l->ssm_norm, &rn, "ssm_norm");
    return d->conv1d && d->dt && d->a && d->norm ? 0 : -1;
}

void pn_q4c_gdn_free(pn_q4c_gdn *d) {
    pn_q4c_weight_free(&d->qkv);
    pn_q4c_weight_free(&d->z);
    pn_q4c_weight_free(&d->beta);
    pn_q4c_weight_free(&d->alpha);
    pn_q4c_weight_free(&d->out);
    fc_buffer_free(d->conv1d);
    fc_buffer_free(d->dt);
    fc_buffer_free(d->a);
    fc_buffer_free(d->norm);
    memset(d, 0, sizeof(*d));
}

int pn_q4c_qsa_upload(const pn_q4c *g, fc_cuda_ctx *ctx, int p, int il, pn_q4c_qsa *d) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_qwen4exp_layer *l = pn_qwen4exp_block(g->m, il);
    const uint64_t hd = (uint64_t)hp->head_dim_k, nq = (uint64_t)hp->n_head * 2 * hd;
    const uint64_t nk = (uint64_t)hp->n_head_kv * hd;
    const int merged = l->attn_q.data == NULL;
    const pn_qwen4exp_tensor *tq = merged ? &l->attn_qkv : &l->attn_q;
    const pn_qwen4exp_tensor *tk = merged ? &l->attn_qkv : &l->attn_k;
    const pn_qwen4exp_tensor *tv = merged ? &l->attn_qkv : &l->attn_v;
    const int q = pn_q4c_qsa_slot(g, il, p);
    const pn_q4c_runs ro = one_run(0, (uint64_t)g->loc[p].out0, (uint64_t)g->loc[p].out);
    const pn_q4c_runs re = one_run(0, 0, (uint64_t)hp->n_embd);
    const pn_q4c_runs rc = one_run(0, (uint64_t)(q < 0 ? 0 : q) * g->qloc.n_head * hd,
                                   (uint64_t)g->qloc.n_head * hd);
    memset(d, 0, sizeof(*d));
    if (q < 0)   /* this rank holds none of the layer's QSA: only its o_proj output rows */
        return g->tp_ar ? 0 : pn_q4c_weight_runs(ctx, &l->attn_output, &ro, &d->o, "attn_output");
    const uint64_t qh = (uint64_t)g->qloc.n_head * 2 * hd, kh = (uint64_t)g->qloc.n_head_kv * hd;
    const pn_q4c_runs rq = one_run(0, (uint64_t)q * qh, qh);
    const pn_q4c_runs rk = one_run(merged ? nq : 0, (uint64_t)q * kh, kh);
    const pn_q4c_runs rv = one_run(merged ? nq + nk : 0, (uint64_t)q * kh, kh);
    const pn_q4c_runs riq = one_run(0, 0, (uint64_t)hp->idx_n_head * (uint64_t)hp->idx_head_dim);
    const pn_q4c_runs rik = one_run(0, 0, (uint64_t)hp->idx_head_dim);
    const pn_q4c_runs rh = one_run(0, 0, hd), rih = one_run(0, 0, (uint64_t)hp->idx_head_dim);
    if (pn_q4c_weight_runs(ctx, tq, &rq, &d->q, "attn_q") || pn_q4c_weight_runs(ctx, tk, &rk, &d->k, "attn_k") ||
        pn_q4c_weight_runs(ctx, tv, &rv, &d->v, "attn_v") ||
        (g->tp_ar ? cols_weight(ctx, &l->attn_output, &rc, &re, &d->o, "attn_output")
                  : pn_q4c_weight_runs(ctx, &l->attn_output, &ro, &d->o, "attn_output")) ||
        pn_q4c_weight_runs(ctx, &l->idx_q_proj, &riq, &d->idx_q, "indexer q_proj") ||
        pn_q4c_weight_runs(ctx, &l->idx_k_proj, &rik, &d->idx_k, "indexer k_proj"))
        return -1;
    d->q_norm = pn_q4c_f32_runs(ctx, &l->attn_q_norm, &rh, "attn_q_norm");
    d->k_norm = pn_q4c_f32_runs(ctx, &l->attn_k_norm, &rh, "attn_k_norm");
    d->idx_q_norm = pn_q4c_f32_runs(ctx, &l->idx_q_norm, &rih, "indexer q_norm");
    d->idx_k_norm = pn_q4c_f32_runs(ctx, &l->idx_k_norm, &rih, "indexer k_norm");
    return d->q_norm && d->k_norm && d->idx_q_norm && d->idx_k_norm ? 0 : -1;
}

void pn_q4c_qsa_free(pn_q4c_qsa *d) {
    pn_q4c_weight_free(&d->q);
    pn_q4c_weight_free(&d->k);
    pn_q4c_weight_free(&d->v);
    pn_q4c_weight_free(&d->o);
    pn_q4c_weight_free(&d->idx_q);
    pn_q4c_weight_free(&d->idx_k);
    fc_buffer_free(d->q_norm);
    fc_buffer_free(d->k_norm);
    fc_buffer_free(d->idx_q_norm);
    fc_buffer_free(d->idx_k_norm);
    memset(d, 0, sizeof(*d));
}

/* Expert e's gate (part 0) or up (part 1) tensor and first row, merged or split form. */
static const pn_qwen4exp_tensor *expert_src(const pn_qwen4exp_layer *l, int e, int part, int ff,
                                            uint64_t *r0) {
    if (l->ffn_gate_up_exps.data) {
        *r0 = (uint64_t)(2 * e + part) * (uint64_t)ff;
        return &l->ffn_gate_up_exps;
    }
    *r0 = (uint64_t)e * (uint64_t)ff;
    return part ? &l->ffn_up_exps : &l->ffn_gate_exps;
}

/* The raw rows of runs (malloc'd), for the grouped repack. */
static uint8_t *rows_of(const pn_qwen4exp_tensor *t, const pn_q4c_runs *r, size_t raw, size_t *n) {
    size_t total = 0;
    for (int i = 0; i < r->n; i++)
        total += (size_t)r->len[i];
    uint8_t *buf = malloc(raw * (total ? total : 1)), *dst = buf;
    for (int i = 0; buf && i < r->n; i++) {
        memcpy(dst, (const uint8_t *)t->data + (size_t)r->r0[i] * raw, (size_t)r->len[i] * raw);
        dst += (size_t)r->len[i] * raw;
    }
    *n = total;
    return buf;
}

/* runs of t in fc_moe_repack layout on ctx; Q8_0 in the 272-B half-scale layout when half
 * (the file's bytes; the same kernels' bits, picked by the row stride). */
static fc_buffer *grouped_upload(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, const pn_q4c_runs *r,
                                 int half, int *stride) {
    const int cols = (int)t->ne[0];
    const size_t raw = pn_gguf_type_size(t->type, (size_t)cols);
    const size_t rp = half ? fc_moe_repack_q80h_row_bytes(cols)
                           : fc_moe_repack_row_bytes((int)t->type, cols);
    size_t n = 0;
    uint8_t *src = rows_of(t, r, raw, &n), *dst = rp ? malloc(rp * n) : NULL;
    fc_buffer *b = NULL;
    if (src && dst &&
        (half ? fc_moe_repack_q80h_weight(src, dst, (long)n, cols)
              : fc_moe_repack_weight((int)t->type, src, dst, (long)n, cols)) == 0)
        b = fc_buffer_from_ptr_ctx(ctx, dst, rp * n);
    free(src);
    free(dst);
    *stride = (int)rp;
    return b;
}

static int moe_grouped_ok(fc_cuda_ctx *ctx, const pn_qwen4exp_hparams *hp, const pn_qwen4exp_layer *l,
                          int down_cols) {
    uint64_t r0 = 0;
    const pn_qwen4exp_tensor *gt = expert_src(l, 0, 0, hp->expert_ff, &r0);
    const int t = (int)gt->type;
    return t == (int)l->ffn_down_exps.type &&
           fc_moe_repack_row_bytes(t, hp->n_embd) != 0 &&
           fc_moe_repack_row_bytes(t, down_cols) != 0 &&
           fc_moe_gateup_quant_available_ctx(ctx, t) && fc_moe_down_quant_available_ctx(ctx, t);
}

static int moe_experts_each(fc_cuda_ctx *ctx, int ne, int ffl, int out, const pn_qwen4exp_tensor *const *tp,
                            const pn_q4c_runs *rg, const pn_qwen4exp_tensor *down, const pn_q4c_runs *rd,
                            pn_q4c_moe *d);

/* The rank's rows of every expert: gate / up rows [p ff_loc, ...) and down output rows. */
static int moe_experts_upload(const pn_q4c *g, fc_cuda_ctx *ctx, int p, const pn_qwen4exp_layer *l,
                              pn_q4c_moe *d) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int ne = hp->n_expert, ff = hp->expert_ff, ffl = g->loc[p].ff, out = g->loc[p].out;
    const uint64_t f0 = (uint64_t)g->loc[p].ff0, o0 = (uint64_t)g->loc[p].out0;
    /* tp_ar: every down row of the rank's ff columns (a column copy of the tensor) */
    const uint64_t dr0 = g->tp_ar ? 0 : o0, dn = g->tp_ar ? (uint64_t)hp->n_embd : (uint64_t)out;
    pn_q4c_runs rg[2] = { { 0 }, { 0 } }, rd = { 0 };
    const pn_qwen4exp_tensor *tp[2] = { NULL, NULL };
    for (int e = 0; e < ne; e++) {
        for (int part = 0; part < 2; part++) {
            uint64_t r0 = 0;
            tp[part] = expert_src(l, e, part, ff, &r0);
            pn_q4c_runs_add(&rg[part], r0 + f0, (uint64_t)ffl);
        }
        pn_q4c_runs_add(&rd, (uint64_t)e * (uint64_t)hp->n_embd + dr0, dn);
    }
    pn_qwen4exp_tensor dc = l->ffn_down_exps;
    if (g->tp_ar) {
        const pn_q4c_runs rf = one_run(0, f0, (uint64_t)ffl);
        if (pn_q4c_tensor_cols(&l->ffn_down_exps, &rf, &dc, "ffn_down_exps") != 0)
            return -1;
    }
    int rc = 0;
    d->grouped = moe_grouped_ok(ctx, hp, l, (int)dc.ne[0]);
    if (d->grouped) {
        d->exp_type = (int)l->ffn_down_exps.type;
        const int half = !g->moe_q80_wide && d->exp_type == GGUF_QUANT_Q8_0 &&
                         fc_moe_q80h_available_ctx(ctx);
        d->gate_all = grouped_upload(ctx, tp[0], &rg[0], half, &d->gate_up_stride);
        d->up_all = grouped_upload(ctx, tp[1], &rg[1], half, &d->gate_up_stride);
        d->down_all = grouped_upload(ctx, &dc, &rd, half, &d->down_stride);
        rc = d->gate_all && d->up_all && d->down_all ? 0 : -1;
    } else {
        rc = moe_experts_each(ctx, ne, ffl, (int)dn, tp, rg, &dc, &rd, d);
    }
    if (g->tp_ar)
        free((void *)dc.data);
    return rc;
}

/* The experts one weight each (the grouped kernels refuse the shape). */
static int moe_experts_each(fc_cuda_ctx *ctx, int ne, int ffl, int out, const pn_qwen4exp_tensor *const *tp,
                            const pn_q4c_runs *rg, const pn_qwen4exp_tensor *down, const pn_q4c_runs *rd,
                            pn_q4c_moe *d) {
    d->gate_exp = calloc((size_t)ne, sizeof(*d->gate_exp));
    d->up_exp = calloc((size_t)ne, sizeof(*d->up_exp));
    d->down_exp = calloc((size_t)ne, sizeof(*d->down_exp));
    if (!d->gate_exp || !d->up_exp || !d->down_exp)
        return -1;
    for (int e = 0; e < ne; e++) {
        const pn_q4c_runs g1 = one_run(rg[0].r0[e], 0, (uint64_t)ffl);
        const pn_q4c_runs u1 = one_run(rg[1].r0[e], 0, (uint64_t)ffl);
        const pn_q4c_runs d1 = one_run(rd->r0[e], 0, (uint64_t)out);
        if (pn_q4c_weight_runs(ctx, tp[0], &g1, &d->gate_exp[e], "expert gate") ||
            pn_q4c_weight_runs(ctx, tp[1], &u1, &d->up_exp[e], "expert up") ||
            pn_q4c_weight_runs(ctx, down, &d1, &d->down_exp[e], "expert down"))
            return -1;
    }
    return 0;
}

int pn_q4c_moe_upload(const pn_q4c *g, fc_cuda_ctx *ctx, int p, int il, pn_q4c_moe *d) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_qwen4exp_layer *l = pn_qwen4exp_block(g->m, il);
    const pn_q4c_runs rr = one_run(0, 0, (uint64_t)hp->n_expert);
    const pn_q4c_runs rs = one_run(0, (uint64_t)g->loc[p].ff0, (uint64_t)g->loc[p].sff);
    const pn_q4c_runs ro = one_run(0, (uint64_t)g->loc[p].out0, (uint64_t)g->loc[p].out);
    const pn_q4c_runs r1 = one_run(0, 0, (uint64_t)hp->n_embd);
    if (pn_q4c_weight_runs(ctx, &l->ffn_gate_inp, &rr, &d->router, "ffn_gate_inp") ||
        pn_q4c_weight_runs(ctx, &l->ffn_gate_shexp, &rs, &d->gate_shexp, "ffn_gate_shexp") ||
        pn_q4c_weight_runs(ctx, &l->ffn_up_shexp, &rs, &d->up_shexp, "ffn_up_shexp") ||
        (g->tp_ar ? cols_weight(ctx, &l->ffn_down_shexp, &rs, &r1, &d->down_shexp, "ffn_down_shexp")
                  : pn_q4c_weight_runs(ctx, &l->ffn_down_shexp, &ro, &d->down_shexp, "ffn_down_shexp")))
        return -1;
    d->gate_inp_shexp = pn_q4c_f32_runs(ctx, &l->ffn_gate_inp_shexp, &r1, "ffn_gate_inp_shexp");
    return d->gate_inp_shexp ? moe_experts_upload(g, ctx, p, l, d) : -1;
}

void pn_q4c_moe_free(pn_q4c_moe *d, int ne) {
    pn_q4c_weight_free(&d->router);
    pn_q4c_weight_free(&d->gate_shexp);
    pn_q4c_weight_free(&d->up_shexp);
    pn_q4c_weight_free(&d->down_shexp);
    fc_buffer_free(d->gate_inp_shexp);
    fc_buffer_free(d->gate_all);
    fc_buffer_free(d->up_all);
    fc_buffer_free(d->down_all);
    for (int e = 0; d->gate_exp && d->up_exp && d->down_exp && e < ne; e++) {
        pn_q4c_weight_free(&d->gate_exp[e]);
        pn_q4c_weight_free(&d->up_exp[e]);
        pn_q4c_weight_free(&d->down_exp[e]);
    }
    free(d->gate_exp);
    free(d->up_exp);
    free(d->down_exp);
    memset(d, 0, sizeof(*d));
}

#endif /* USE_CUDA */
