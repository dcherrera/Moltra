/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   inkling2_ctlattn.c
 * @brief  One visit's attention side with chosen roles under a card form (inkling2_ctlattn.h).
 * @status New 2026-12-30 (build 20).
 * @issues None
 * @todo   None
 */
#include "inkling2_ctlattn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "inkling2_attnprobe.h"

/* inkling2_forward.c sigmoidf, as written there */
static float ca_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float *ca_alloc(size_t n) {
    float *p = calloc(n ? n : 1, sizeof(float));

    if (!p)
        abort();
    return p;
}

static float *ca_copy(const float *x, size_t n) {
    float *p = ca_alloc(n);

    memcpy(p, x, n * sizeof(float));
    return p;
}

/* elements whose bits differ */
static int ca_differ(const float *a, const float *b, int n) {
    int d = 0;

    for (int i = 0; i < n; i++)
        d += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return d;
}

/* Role j's normed attention input under `form`: through its controller on a loop visit, else the mix output at the
 * form's piece format into the norm (the card's norm reads the mix's strip). */
static void ca_role_input(const pn_ik_model *m, const pn_ik_layer *L, const pn_ik_ca_visit *vt, int j, unsigned form,
                          pn_ik_cf_mv_fn mv, void *mv_user, float *out) {
    const pn_ik_hparams *hp = &m->hp;
    const int E = hp->n_embd;
    const float *gamma = hp->is_swa[vt->il] ? L->attn_norm : j == 0 ? L->q_norm : j == 1 ? L->k_norm : L->v_norm;

    if (vt->msgs) {
        pn_ik_control_form_at(L, j, gamma, E, hp->gate_rank, hp->eps, vt->in[j], vt->msgs + (size_t)j * (size_t)E, form,
                              mv, mv_user, out);
        return;
    }
    for (int i = 0; i < E; i++)
        out[i] = pn_ik_cf_piece(vt->in[j][i], form & 3u);
    pn_ik_rmsnorm(out, gamma, E, hp->eps, out);
}

void pn_ik_ctl_attn(const pn_ik_model *m, const pn_ik_ca_visit *vt, unsigned flags, pn_ik_cf_mv_fn mv, void *mv_user,
                    float *av, int diff[3]) {
    const pn_ik_hparams *hp = &m->hp;
    const pn_ik_layer *L = &m->layers[vt->il];
    const int E = hp->n_embd, hd = hp->head_dim, H = hp->n_head, KVH = hp->n_head_kv, group = H / KVH;
    const int QD = hd * H, KD = hd * KVH, NR = hp->n_rel * H, n = vt->pos + 1, past = hp->conv - 1;
    const int global = !hp->is_swa[vt->il];
    const unsigned form = flags & PN_IK_CF_ALL;
    const float scale = 1.0f / sqrtf((float)hd);
    float *krow = vt->k + (size_t)vt->pos * (size_t)KD, *vrow = vt->v + (size_t)vt->pos * (size_t)KD;
    float *k0 = ca_copy(krow, (size_t)KD), *v0 = ca_copy(vrow, (size_t)KD), *nin = ca_alloc((size_t)E);
    float *q = ca_copy(vt->q, (size_t)QD), *r = ca_copy(vt->r, (size_t)NR), *sink = ca_copy(vt->sink, (size_t)H);
    float *gate = ca_copy(vt->gate, (size_t)QD), *kvp = ca_alloc((size_t)KD), *dyn = ca_alloc((size_t)(hp->conv * KVH));
    float *hist = ca_alloc((size_t)(past > 0 ? past : 1) * (size_t)(E > KD ? E : KD));
    float *ov = ca_alloc((size_t)QD), *wo = ca_alloc((size_t)E);

    diff[0] = diff[1] = diff[2] = 0;
    if (flags & PN_IK_AF_Q) { /* attention(): wq, wrel, the clips, tau, wsink, wgate */
        ca_role_input(m, L, vt, 0, form, mv, mv_user, nin);
        mv(mv_user, &L->wq, nin, q);
        mv(mv_user, &L->wrel, nin, r);
        for (int h = 0; h < H; h++) {
            pn_ik_clip(q + h * hd, L->q_clip + h * hd, hd, hp->qk_clip);
            pn_ik_clip(r + h * hp->n_rel, L->rel_clip + h * hp->n_rel, hp->n_rel, hp->rel_clip);
        }
        if (global) {
            for (int i = 0; i < QD; i++)
                q[i] *= vt->tau;
            for (int i = 0; i < NR; i++)
                r[i] *= vt->tau;
        }
        mv(mv_user, &L->wsink, nin, sink);
        mv(mv_user, &L->wgate, nin, gate);
        diff[0] = ca_differ(q, vt->q, QD) + ca_differ(r, vt->r, NR) + ca_differ(sink, vt->sink, H) +
                  ca_differ(gate, vt->gate, QD);
    }
    for (int j = 1; j <= 2; j++) { /* k then v: the projection (+ the dynamic taps), the conv, clip or norm */
        float *row = j == 1 ? krow : vrow;

        if (!(flags & (j == 1 ? PN_IK_AF_K : PN_IK_AF_V)))
            continue;
        ca_role_input(m, L, vt, j, form, mv, mv_user, nin);
        mv(mv_user, j == 1 ? &L->wk : &L->wv, nin, kvp);
        if (global)
            mv(mv_user, j == 1 ? &L->wk_dyn : &L->wv_dyn, nin, dyn);
        if (past > 0)
            memcpy(hist, j == 1 ? vt->hk : vt->hv, (size_t)past * (size_t)KD * sizeof(float));
        pn_ik_conv(kvp, j == 1 ? L->k_conv : L->v_conv, hist, hp->conv, KD, global ? dyn : NULL, KVH, row);
        for (int g = 0; g < KVH; g++)
            if (j == 1)
                pn_ik_clip(row + g * hd, NULL, hd, hp->qk_clip);
            else
                pn_ik_rmsnorm(row + g * hd, NULL, hd, hp->eps, row + g * hd);
        diff[j] = ca_differ(row, j == 1 ? k0 : v0, KD);
    }
    for (int h = 0; h < H; h++) { /* ref64's probe on the cache with this row */
        const int g = h / group;
        const pn_ik_probe pb = {q + h * hd, r + h * hp->n_rel, vt->k + (size_t)g * (size_t)hd,
                                vt->v + (size_t)g * (size_t)hd, L->rel_bias, n, hd, KD, hp->n_rel,
                                L->rel_bias ? L->rel_rows : 0, hp->is_swa[vt->il] ? hp->swa : 0, sink[h], scale};

        pn_ik_probe_attend(&pb, PN_IK_PROBE_F64, 256, ov + (size_t)h * (size_t)hd, NULL, NULL);
    }
    memcpy(krow, k0, (size_t)KD * sizeof(float));
    memcpy(vrow, v0, (size_t)KD * sizeof(float));
    for (int i = 0; i < QD; i++)
        ov[i] *= ca_sigmoid(gate[i]);
    mv(mv_user, &L->wo, ov, wo);
    if (past > 0)
        memcpy(hist, vt->ha, (size_t)past * (size_t)E * sizeof(float));
    pn_ik_conv(wo, L->post_conv, hist, hp->conv, E, NULL, 0, av);
    free(k0), free(v0), free(nin), free(q), free(r), free(sink), free(gate), free(kvp), free(dyn), free(hist), free(ov);
    free(wo);
}
