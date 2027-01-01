/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_verify.c
 * @brief  Qwen4 K80 forward: the speculative verify (a sequence's next tokens as rows of one
 *         batched pass) and its commit (keep a prefix of them).
 *
 * A verify is the batched step's pass with several rows of one sequence: row j of a sequence at
 * its position + j, the stateful phases row by row in order (qwen4exp_cuda_slots.c), so each row
 * sees the state the rows before it left, exactly as consecutive steps would, and its logits are a
 * step's bits. The pass writes state for every row; a commit that keeps n_accept < rows puts back
 * what the rejected rows changed and later passes need:
 *   - each GDN layer's conv and recurrent state: copied after every row but a sequence's last
 *     (pn_q4c_verify_keep), the copy of row n_accept - 1 restored;
 *   - the QSA indexer's raw-key ring (slot = position % compress_ratio): saved before the pass,
 *     the rejected rows' slots restored (a sequence has at most compress_ratio rows, so they never
 *     share a slot with a kept row);
 *   - the PLE conv ring (slot = position % 9): the slots the rows overwrite saved before the pass,
 *     the rejected rows' restored;
 *   - the engram hash history (host): saved, then the kept tokens pushed again.
 * What the rejected rows left past the new position (K / V rows, pooled keys of blocks they
 * completed, MTP slots) is never read before a later row writes it again: every read is bounded
 * by the reading row's position. The Q4 / Q8W fp16 window ring is not (it wraps over kept rows),
 * so those KV formats are refused.
 *
 * RED arms (gates only), PN_Q4_VERIFY_RED: no_gdn / no_raw / no_ple / no_hist skip one restore,
 * pos shifts every row's position by one. Each must break the bits a gate checks.
 *
 * @status None
 * @issues None
 * @todo   The GDN rows of one sequence as one scan launch (fc_ssm_*_seq with snapshots).
 */
#ifdef USE_CUDA

#include "qwen4exp_forward_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen4exp_cuda_internal.h"

_Static_assert(PN_Q4C_VROWS == PN_QWEN4EXP_CUDA_VERIFY_ROWS &&
                   PN_Q4C_VSEQ_ROWS == PN_QWEN4EXP_CUDA_VERIFY_SEQ_ROWS,
               "one verify row limit");

typedef struct pn_qwen4exp_cuda pn_q4c;

/* PN_Q4_VERIFY_RED (read once): 0 off, else the arm. */
enum { RED_OFF, RED_NO_GDN, RED_NO_RAW, RED_NO_PLE, RED_NO_HIST, RED_POS, RED_TOPK };
static int red_arm(void) {
    static int arm = -1;
    if (arm < 0) {
        const char *v = getenv("PN_Q4_VERIFY_RED");
        static const char *names[] = { "", "no_gdn", "no_raw", "no_ple", "no_hist", "pos", "topk" };
        arm = RED_OFF;
        for (int i = 1; v && i < (int)(sizeof(names) / sizeof(names[0])); i++)
            if (strcmp(v, names[i]) == 0)
                arm = i;
        if (arm != RED_OFF)
            fprintf(stderr, "qwen4exp cuda: RED PN_Q4_VERIFY_RED=%s (gates only)\n", v);
    }
    return arm;
}

/* Rank p's GDN conv / recurrent state bytes of a layer (p < 0: the largest rank's). */
static size_t conv_bytes(const pn_q4c *g, int p) {
    const pn_q4c_local *L = p < 0 ? &g->lmax : &g->loc[p];
    return (size_t)L->conv * (size_t)(g->m->hp.ssm_conv - 1) * sizeof(float);
}

static size_t ssm_bytes(const pn_q4c *g, int p) {
    const size_t S = (size_t)g->m->hp.ssm_state;
    return S * S * (size_t)(p < 0 ? g->lmax.nv : g->loc[p].nv) * sizeof(float);
}

static size_t raw_bytes(const pn_q4c *g) {
    return (size_t)g->m->hp.compress_ratio * (size_t)g->m->hp.idx_head_dim *
           (g->idx_f16 ? 2 : sizeof(float));
}

static size_t hcd_bytes(const pn_q4c *g) {
    return (size_t)g->m->hp.hc_count * (size_t)g->m->hp.n_embd * sizeof(float);
}

/* Layers of trunk stage s: GDN (gdn = 1) or QSA. */
static int stage_layers(const pn_q4c *g, int s, int gdn) {
    int k = 0;
    for (int il = g->layer_lo[s]; il < g->layer_lo[s + 1]; il++)
        k += g->m->hp.is_recurrent[il] == gdn;
    return k;
}

/* The QSA layers of stage s before il. */
static int qsa_index(const pn_q4c *g, int s, int il) {
    return (il - g->layer_lo[s]) - pn_q4c_gdn_index(g, s, il);
}

int pn_q4c_verify_refuse(const pn_q4c *g, const char *what) {
    if (!g || !g->v_pending)
        return 0;
    fprintf(stderr, "qwen4exp cuda: %s refused: a verify waits for %d commit(s)\n", what,
            g->v_pending);
    return -1;
}

void pn_q4c_verify_keep(pn_q4c *g, pn_q4c_die *dv, int p, int il, int t, int which) {
    if (!g->v_snap || g->v_slot[t] < 0)
        return;
    const int s = pn_q4c_stage_of(g, il);
    const size_t cb = conv_bytes(g, p), sb = ssm_bytes(g, p);
    const size_t off = ((size_t)g->v_slot[t] * (size_t)stage_layers(g, s, 1) +
                        (size_t)pn_q4c_gdn_index(g, s, il)) * (cb + sb) + (which ? cb : 0);
    const pn_q4c_layer_state *st = &g->seq[g->row_seq[t]].st[p][il];
    fc_buffer_copy_d2d_ctx(dv->ctx, dv->vsnap, off, which ? st->ssm_state : st->conv_state, 0,
                           which ? sb : cb);
}

/* Rollback buffers for `slots` row snapshots (grown, never shrunk). 0 or -1. */
static int rollback_alloc(pn_q4c *g, int slots) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++) {
            pn_q4c_die *dv = &g->die[s][p];
            const size_t snap = (size_t)slots * (size_t)stage_layers(g, s, 1) *
                                (conv_bytes(g, p) + ssm_bytes(g, p));
            if (slots > g->v_cap && snap > 0) {
                fc_buffer_free(dv->vsnap);
                if (!(dv->vsnap = fc_buffer_alloc_ctx(dv->ctx, snap)))
                    return -1;
            }
            const size_t raw = (size_t)PN_Q4C_MAX_SEQ * (size_t)stage_layers(g, s, 0) * raw_bytes(g);
            if (!dv->vraw && raw > 0 && !(dv->vraw = fc_buffer_alloc_ctx(dv->ctx, raw)))
                return -1;
            if (hp->ple_layer >= 0 && s == g->ple_stage && !dv->vring &&
                !(dv->vring = fc_buffer_alloc_ctx(dv->ctx, PN_Q4C_VROWS * hcd_bytes(g))))
                return -1;
        }
    if (slots > g->v_cap)
        g->v_cap = slots;
    if (!g->v_h && !(g->v_h = malloc(PN_Q4C_VROWS * hcd_bytes(g))))
        return -1;
    return 0;
}

/* Before the pass: every sequence's QSA raw rings, the PLE ring slots the rows will write. */
static void rollback_save(pn_q4c *g, const int *seqs, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const size_t rb = raw_bytes(g), hb = hcd_bytes(g);
    for (int t = 0; t < n; t++) {
        pn_q4c_seq *q = &g->seq[seqs[t]];
        if (q->v_row[0] == t)   /* the sequence's first row: its rings */
            for (int il = 0; il < hp->n_layer; il++) {
                if (hp->is_recurrent[il])
                    continue;
                const int s = pn_q4c_stage_of(g, il);
                const size_t off = ((size_t)q->v_ord * (size_t)stage_layers(g, s, 0) +
                                    (size_t)qsa_index(g, s, il)) * rb;
                for (int p = 0; p < g->n_rank; p++)
                    fc_buffer_copy_d2d_ctx(g->die[s][p].ctx, g->die[s][p].vraw, off,
                                           q->st[p][il].raw_ring, 0, rb);
            }
        for (int p = 0; hp->ple_layer >= 0 && p < g->n_rank; p++) {
            pn_q4c_die *dv = &g->die[g->ple_stage][p];
            fc_buffer_copy_d2d_ctx(dv->ctx, dv->vring, (size_t)t * hb, q->ring[p],
                                   (size_t)(g->v_pos[t] % FC_PLE_RING_TOKENS) * hb, hb);
        }
    }
}

/* Rows' greedy tokens from the device: each lm_head shard's top 1 of every row, the best across
 * shards (ties to the lower id: shards hold rising vocab ranges). After pn_q4c_slots_head. */
static int rows_top1(pn_q4c *g, int n, int *top1) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int last = g->n_stage - 1;
    int idx[PN_Q4C_VROWS];
    float val[PN_Q4C_VROWS], best[PN_Q4C_VROWS];
    const int parts = g->side ? g->n_shard : g->n_rank;
    if (g->side) {   /* the head mixer's rows to every shard, one batched lm_head each */
        pn_q4c_die *dv = &g->die[last][0];
        const size_t mb = (size_t)n * (size_t)hp->n_embd * sizeof(float);
        fc_sync_ctx(dv->ctx);
        fc_buffer_to_cpu_n(dv->sc.m, g->xfer_host, mb);
        for (int i = 0; i < g->n_shard; i++) {
            pn_q4c_shard *sh = &g->shard[i];
            fc_buffer_from_cpu_n(sh->slot_m, g->xfer_host, mb);
            if (pn_q4c_matvec_n(sh->ctx, &sh->lm_head, sh->slot_m, sh->slot_logits, n) != 0)
                return -1;
        }
    }
    for (int i = 0; i < parts; i++) {
        fc_cuda_ctx *c = g->side ? g->shard[i].ctx : g->die[last][i].ctx;
        fc_buffer *lg = g->side ? g->shard[i].slot_logits : g->die[last][i].slot_logits;
        const int v0 = g->side ? g->shard[i].vocab_begin : g->loc[i].vocab0;
        const int vn = g->side ? g->shard[i].vocab_end - v0 : g->loc[i].vocab;
        if (fc_topk_logits_slots_ctx(c, lg, n, vn, 1, idx, val) != 0)
            return -1;
        for (int t = 0; t < n; t++)
            if (i == 0 || val[t] > best[t]) {
                best[t] = val[t];
                top1[t] = v0 + idx[t];
            }
    }
    return 0;
}

/* Host argmax (lowest id on a tie). */
static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[b])
            b = i;
    return b;
}

/* Rows grouped by sequence: each row's position and snapshot slot, each sequence's rows. 0 or -1. */
static int verify_plan(pn_q4c *g, const int *seqs, const uint32_t *tokens, int n) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const int lim = PN_Q4C_VSEQ_ROWS < hp->compress_ratio ? PN_Q4C_VSEQ_ROWS : hp->compress_ratio;
    int ord = 0, slots = 0;
    for (int t = 0; t < n; t++) {
        const int i = seqs[t];
        if (i < 0 || i >= g->n_seq || g->seq[i].broken || tokens[t] >= (uint32_t)hp->n_vocab) {
            fprintf(stderr, "qwen4exp cuda: verify: row %d (sequence %d, token %u) refused: unknown, "
                    "failed before or out of range\n", t, i, tokens[t]);
            return -1;
        }
        g->seq[i].v_rows = 0;
    }
    for (int t = 0; t < n; t++) {
        pn_q4c_seq *q = &g->seq[seqs[t]];
        if (q->v_rows == 0) {
            q->v_ord = ord++;
            q->v_ple = q->ple_ctx;
        }
        if (q->v_rows >= lim || q->n + q->v_rows >= g->cap) {
            fprintf(stderr, "qwen4exp cuda: verify: sequence %d: more than %d rows or past the cap\n",
                    seqs[t], lim);
            return -1;
        }
        g->v_pos[t] = q->n + q->v_rows + (red_arm() == RED_POS);
        g->v_tok[t] = tokens[t];
        q->v_row[q->v_rows++] = t;
    }
    for (int t = 0; t < n; t++) {   /* a snapshot for every row a commit can stop at */
        const pn_q4c_seq *q = &g->seq[seqs[t]];
        g->v_slot[t] = q->v_row[q->v_rows - 1] == t ? -1 : slots++;
    }
    g->v_pending = ord;
    g->v_n = n;
    return rollback_alloc(g, slots > 0 ? slots : 1);
}

int pn_qwen4exp_cuda_verify(pn_qwen4exp_cuda *g, const int *seqs, const uint32_t *tokens, int n,
                            float *logits, int *top1, float *h) {
    if (!g || !seqs || !tokens || n < 1 || n > PN_Q4C_VROWS || n > g->rows ||
        pn_q4c_pipe_refuse(g, "verify"))
        return -1;
    if (pn_qwen4exp_kv_shadowed(g->kv_type)) {
        fprintf(stderr, "qwen4exp cuda: verify: %s KV has no rollback (f32 / f16 / Q8_0 only)\n",
                pn_qwen4exp_kv_name(g->kv_type));
        return -1;
    }
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    int cur = 0;
    if (pn_q4c_slot_buffers(g) != 0 || verify_plan(g, seqs, tokens, n) != 0) {
        for (int t = 0; t < n; t++)
            if (seqs[t] >= 0 && seqs[t] < g->n_seq)
                g->seq[seqs[t]].v_rows = 0;
        g->v_pending = 0;
        return -1;
    }
    pn_q4c_slog_begin(g, "verify", n, g->v_pos[0]);
    pn_q4c_slog_gpu(g, 0, 0);
    rollback_save(g, seqs, n);
    g->row_seq = seqs;
    g->row_pos = g->v_pos;
    g->v_snap = 1;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            fc_buffer_from_cpu_n(g->die[s][p].slot_pos, g->v_pos, (size_t)n * sizeof(int));
    pn_q4c_slog_lap(g, PN_Q4L_SETUP);
    if (g->side && pn_q4c_embed_rows(g, tokens, n, cur) != 0)
        goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_EMBED);
    if (hp->ple_layer >= 0 && pn_q4c_engram_issue(g, tokens, n) != 0)
        goto fail;
    pn_q4c_slog_lap(g, PN_Q4L_ENGRAM);
    if (pn_q4c_trunk(g, tokens, n, 0, &cur, 0) != 0)
        goto fail;
    g->v_snap = 0;
    if (logits) {
        /* full rows whatever g->topk: a top-k row's refill reads its sequence's last row, and a
         * verify gives one sequence several (red topk: keep the top-k rows) */
        const int topk = g->topk;
        if (red_arm() != RED_TOPK)
            g->topk = 0;
        const int rc = pn_q4c_slots_finish(g, cur, n, logits, 1);
        g->topk = topk;
        if (rc != 0)
            goto fail;
        for (int t = 0; top1 && t < n; t++)
            top1[t] = argmax(logits + (size_t)t * (size_t)hp->n_vocab, hp->n_vocab);
    } else {
        pn_q4c_slog_gpu(g, g->n_stage - 1, 1);
        if (pn_q4c_slots_head(g, cur, n, top1 != NULL) != 0 || (top1 && rows_top1(g, n, top1) != 0))
            goto fail;
        pn_q4c_slog_lap(g, PN_Q4L_HEAD);
        pn_q4c_sync_all(g);
    }
    if (h || g->mtp) {   /* the head mixer's fused combine left each row's residual in X[1 - cur] */
        fc_buffer_to_cpu_n(g->die[g->n_stage - 1][0].sc.X[1 - cur], g->v_h, (size_t)n * hcd_bytes(g));
        if (h)
            memcpy(h, g->v_h, (size_t)n * hcd_bytes(g));
    }
    pn_q4c_slog_end(g);
    g->row_seq = NULL;
    g->row_pos = NULL;
    return 0;

fail:
    pn_q4c_sync_all(g);
    for (int t = 0; t < n; t++) {
        g->seq[seqs[t]].broken = 1;
        g->seq[seqs[t]].v_rows = 0;
    }
    g->v_pending = 0;
    g->v_snap = 0;
    g->row_seq = NULL;
    g->row_pos = NULL;
    return -1;
}

int pn_qwen4exp_cuda_commit(pn_qwen4exp_cuda *g, int seq, int n_accept) {
    if (!g || seq < 0 || seq >= g->n_seq || !g->seq[seq].v_rows || n_accept < 1 ||
        n_accept > g->seq[seq].v_rows) {
        fprintf(stderr, "qwen4exp cuda: commit: sequence %d has no verify waiting, or %d rows is "
                "out of range\n", seq, n_accept);
        return -1;
    }
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    pn_q4c_seq *q = &g->seq[seq];
    const int red = red_arm();
    if (n_accept < q->v_rows) {
        const size_t rb = raw_bytes(g), hb = hcd_bytes(g);
        const size_t rs = rb / (size_t)hp->compress_ratio;
        const int keep = g->v_slot[q->v_row[n_accept - 1]];
        for (int il = 0; il < hp->n_layer; il++) {
            const int s = pn_q4c_stage_of(g, il);
            for (int p = 0; p < g->n_rank; p++) {
                pn_q4c_die *dv = &g->die[s][p];
                pn_q4c_layer_state *st = &q->st[p][il];
                const size_t cb = conv_bytes(g, p), sb = ssm_bytes(g, p);
                if (hp->is_recurrent[il]) {
                    if (red == RED_NO_GDN)
                        continue;
                    const size_t off = ((size_t)keep * (size_t)stage_layers(g, s, 1) +
                                        (size_t)pn_q4c_gdn_index(g, s, il)) * (cb + sb);
                    fc_buffer_copy_d2d_ctx(dv->ctx, st->conv_state, 0, dv->vsnap, off, cb);
                    fc_buffer_copy_d2d_ctx(dv->ctx, st->ssm_state, 0, dv->vsnap, off + cb, sb);
                    continue;
                }
                const size_t base = ((size_t)q->v_ord * (size_t)stage_layers(g, s, 0) +
                                     (size_t)qsa_index(g, s, il)) * rb;
                for (int j = n_accept; red != RED_NO_RAW && j < q->v_rows; j++) {
                    const size_t slot = (size_t)(g->v_pos[q->v_row[j]] % hp->compress_ratio) * rs;
                    fc_buffer_copy_d2d_ctx(dv->ctx, st->raw_ring, slot, dv->vraw, base + slot, rs);
                }
            }
        }
        for (int p = 0; hp->ple_layer >= 0 && red != RED_NO_PLE && p < g->n_rank; p++) {
            pn_q4c_die *dv = &g->die[g->ple_stage][p];
            for (int j = n_accept; j < q->v_rows; j++) {
                const int t = q->v_row[j];
                fc_buffer_copy_d2d_ctx(dv->ctx, q->ring[p],
                                       (size_t)(g->v_pos[t] % FC_PLE_RING_TOKENS) * hb, dv->vring,
                                       (size_t)t * hb, hb);
            }
        }
        if (hp->ple_layer >= 0 && red != RED_NO_HIST) {
            q->ple_ctx = q->v_ple;
            for (int j = 0; j < n_accept; j++)
                pn_qwen4exp_ple_ctx_push(&q->ple_ctx, hp, g->v_tok[q->v_row[j]]);
        }
    }
    q->n += n_accept;
    q->v_rows = 0;
    g->v_pending--;
    if (g->mtp) {   /* the kept rows join the MTP head's history */
        const size_t hcd = hcd_bytes(g) / sizeof(float);
        uint32_t tok[PN_Q4C_VSEQ_ROWS];
        float *hk = pn_q4c_mtp_hbuf(g);
        int seqv[PN_Q4C_VSEQ_ROWS];
        for (int j = 0; j < n_accept; j++) {
            seqv[j] = seq;
            tok[j] = g->v_tok[q->v_row[j]];
            memcpy(hk + (size_t)j * hcd, g->v_h + (size_t)q->v_row[j] * hcd, hcd * sizeof(float));
        }
        if (pn_q4c_mtp_take(g, seqv, tok, hk, n_accept) != 0)
            return -1;
    }
    return 0;
}

/* FNV-1a 64 over bytes. */
static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = p;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/* Bytes [off, off + n) of a device buffer, hashed. 0 or -1. */
static int hash_dev(uint64_t *h, fc_cuda_ctx *c, fc_buffer *b, size_t off, size_t n, uint8_t *tmp) {
    if (n == 0)
        return 0;
    fc_buffer *v = fc_buffer_offset_view(b, off);
    if (!v)
        return -1;
    fc_sync_ctx(c);
    fc_buffer_to_cpu_n(v, tmp, n);
    fc_buffer_free_view(v);
    *h = fnv(*h, tmp, n);
    return 0;
}

uint64_t pn_qwen4exp_cuda_seq_digest(pn_qwen4exp_cuda *g, int seq) {
    if (!g || seq < 0 || seq >= g->n_seq)
        return 0;
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_q4c_seq *q = &g->seq[seq];
    const int n = q->n, cr = hp->compress_ratio;
    const size_t kvr = pn_qwen4exp_kv_row_bytes(g->kv_type, hp->head_dim_k);
    const size_t ie = g->idx_f16 ? 2 : sizeof(float), key = (size_t)hp->idx_head_dim * ie;
    const size_t hb = hcd_bytes(g);
    size_t most = conv_bytes(g, -1) + ssm_bytes(g, -1) + hb + (size_t)g->cap * kvr +
                  ((size_t)g->cap / (size_t)cr + 1) * key;
    uint8_t *tmp = malloc(most);
    uint64_t h = 1469598103934665603ull;
    int rc = tmp ? 0 : -1;
    h = fnv(h, &n, sizeof(n));
    for (int il = 0; rc == 0 && il < hp->n_layer; il++) {
        const int s = pn_q4c_stage_of(g, il);
        for (int p = 0; rc == 0 && p < g->n_rank; p++) {
            fc_cuda_ctx *c = g->die[s][p].ctx;
            const pn_q4c_layer_state *st = &q->st[p][il];
            if (hp->is_recurrent[il]) {
                rc = hash_dev(&h, c, st->conv_state, 0, conv_bytes(g, p), tmp) ||
                     hash_dev(&h, c, st->ssm_state, 0, ssm_bytes(g, p), tmp);
                continue;
            }
            if (pn_q4c_qsa_slot(g, il, p) < 0)
                continue;
            for (int kh = 0; rc == 0 && kh < g->qloc.n_head_kv; kh++) {   /* rows [0, n) per head */
                const size_t off = (size_t)kh * (size_t)g->cap * kvr;
                rc = hash_dev(&h, c, st->k_cache, off, (size_t)n * kvr, tmp) ||
                     hash_dev(&h, c, st->v_cache, off, (size_t)n * kvr, tmp);
            }
            if (rc == 0)   /* pooled keys of the complete blocks */
                rc = hash_dev(&h, c, st->pool, 0, (size_t)(n / cr) * key, tmp);
            for (int t = n / cr * cr; rc == 0 && t < n; t++)   /* the open block's raw keys */
                rc = hash_dev(&h, c, st->raw_ring, (size_t)(t % cr) * key, key, tmp);
        }
    }
    for (int p = 0; rc == 0 && hp->ple_layer >= 0 && p < g->n_rank; p++)
        for (int t = n > FC_PLE_RING_TOKENS ? n - FC_PLE_RING_TOKENS : 0; rc == 0 && t < n; t++)
            rc = hash_dev(&h, g->die[g->ple_stage][p].ctx, q->ring[p],
                          (size_t)(t % FC_PLE_RING_TOKENS) * hb, hb, tmp);
    if (hp->ple_layer >= 0)
        h = fnv(h, &q->ple_ctx, sizeof(q->ple_ctx));
    free(tmp);
    return rc == 0 ? h : 0;
}

/* Every byte of buffer b (NULL: nothing), hashed in pieces of `piece` bytes. 0 or -1. */
static int hash_buf(uint64_t *h, fc_cuda_ctx *c, fc_buffer *b, uint8_t *tmp, size_t piece) {
    const size_t n = fc_buffer_size(b);
    for (size_t at = 0; at < n; at += piece)
        if (hash_dev(h, c, b, at, n - at < piece ? n - at : piece, tmp) != 0)
            return -1;
    return 0;
}

uint64_t pn_qwen4exp_cuda_weight_digest(pn_qwen4exp_cuda *g, int il, int p, int part) {
    if (!g || il < 0 || il > g->m->hp.n_layer || p < 0 || p >= g->n_rank || part < 0 || part >= PN_Q4C_WD_PARTS)
        return 0;
    enum { PIECE = 64 << 20, MAXB = 16 };
    fc_buffer *b[MAXB] = { NULL };
    int nb = 0;
    fc_cuda_ctx *c;
    if (il == g->m->hp.n_layer) {   /* the head */
        const pn_q4c_hc *hc = &g->head[p];
        c = g->die[pn_q4c_stages(g) - 1][p].ctx;
        if (part == PN_Q4C_WD_HC) {
            b[nb++] = hc->gamma, b[nb++] = hc->down, b[nb++] = hc->inject, b[nb++] = hc->up;
        } else if (part == PN_Q4C_WD_MOE) {
            b[nb++] = g->lm_head[p].buf;
        }
    } else {
        const pn_q4c_layer *l = &g->layers[p][il];
        c = l->ctx;
        switch (part) {
        case PN_Q4C_WD_HC:
            b[nb++] = l->hc_attn.gamma, b[nb++] = l->hc_attn.down, b[nb++] = l->hc_attn.inject;
            b[nb++] = l->hc_attn.up, b[nb++] = l->hc_ffn.gamma, b[nb++] = l->hc_ffn.down;
            b[nb++] = l->hc_ffn.inject, b[nb++] = l->hc_ffn.up;
            break;
        case PN_Q4C_WD_GDN:
            b[nb++] = l->gdn.qkv.buf, b[nb++] = l->gdn.z.buf, b[nb++] = l->gdn.beta.buf;
            b[nb++] = l->gdn.alpha.buf, b[nb++] = l->gdn.out.buf, b[nb++] = l->gdn.conv1d;
            b[nb++] = l->gdn.dt, b[nb++] = l->gdn.a, b[nb++] = l->gdn.norm;
            break;
        case PN_Q4C_WD_QSA:
            b[nb++] = l->qsa.q.buf, b[nb++] = l->qsa.k.buf, b[nb++] = l->qsa.v.buf, b[nb++] = l->qsa.o.buf;
            b[nb++] = l->qsa.idx_q.buf, b[nb++] = l->qsa.idx_k.buf, b[nb++] = l->qsa.q_norm;
            b[nb++] = l->qsa.k_norm, b[nb++] = l->qsa.idx_q_norm, b[nb++] = l->qsa.idx_k_norm;
            break;
        case PN_Q4C_WD_MOE:
            b[nb++] = l->moe.router.buf, b[nb++] = l->moe.gate_shexp.buf, b[nb++] = l->moe.up_shexp.buf;
            b[nb++] = l->moe.down_shexp.buf, b[nb++] = l->moe.gate_inp_shexp;
            break;
        default:   /* PN_Q4C_WD_EXPERTS: the grouped form (the dense fallback is not hashed) */
            b[nb++] = l->moe.gate_all, b[nb++] = l->moe.up_all, b[nb++] = l->moe.down_all;
            break;
        }
    }
    uint64_t h = 1469598103934665603ull;
    uint8_t *tmp = nb ? malloc(PIECE) : NULL;
    int rc = nb == 0 || (tmp && c) ? 0 : -1;
    for (int i = 0; rc == 0 && i < nb; i++) {
        const uint64_t n = fc_buffer_size(b[i]);
        h = fnv(h, &n, sizeof(n));
        rc = hash_buf(&h, c, b[i], tmp, PIECE);
    }
    free(tmp);
    return rc == 0 ? h : 0;
}

int pn_qwen4exp_cuda_expert_check(pn_qwen4exp_cuda *g, int il, int p, size_t diff[3][6], int restore) {
    if (!g || il < 0 || il >= g->m->hp.n_layer || p < 0 || p >= g->n_rank)
        return -1;
    const pn_q4c_layer *l = &g->layers[p][il];
    fc_buffer *b[3] = { l->moe.gate_all, l->moe.up_all, l->moe.down_all };
    for (int i = 0; i < 3; i++) {
        const size_t n = fc_buffer_size(b[i]);
        uint8_t *now = l->moe.keep[i] ? malloc(n ? n : 1) : NULL;
        if (!now)
            return -1;
        fc_sync_ctx(l->ctx);
        fc_buffer_to_cpu_n(b[i], now, n);
        size_t nd = 0, first = 0, last = 0;
        for (size_t j = 0; j < n; j++)
            if (now[j] != l->moe.keep[i][j]) {
                first = nd++ ? first : j;
                last = j;
            }
        diff[i][0] = nd, diff[i][1] = first, diff[i][2] = last, diff[i][3] = n;
        diff[i][4] = n ? l->moe.keep[i][first] : 0, diff[i][5] = n ? now[first] : 0;
        free(now);
        if (restore && nd)
            fc_buffer_from_cpu_n(b[i], l->moe.keep[i], n);
    }
    if (restore)
        fc_sync_ctx(l->ctx);
    return 0;
}

#endif /* USE_CUDA */
