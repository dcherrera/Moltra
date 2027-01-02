/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   qwen4exp_cuda_weights.c
 * @brief  Qwen4 K80 forward: upload the weights to their dies in the layout each kernel reads.
 *
 * Dense matvec weights: Q8_0 repacked (fc_repack_weight), BF16 / F32 rows as stored, each
 * the concatenation of a rank's row runs. HC mixers keep GGUF rows (BF16 / F32 / Q8_0) and go
 * whole to every rank; a Q8_0 mixer stays Q8_0 when the PTX has foundry's Q8_0 HC kernels
 * (the same bits as its F32 widening, a quarter of the bytes), else it is widened to F32,
 * which is exact. A Q8_0 mixer goes up in foundry's lanes layout (fc_hc_q8l_pack: the same
 * bytes permuted, the same bits, fewer load instructions) when the PTX has those kernels;
 * PN_QWEN4_HC_LANES=0 keeps GGUF rows. Here: the primitives, the HC / PLE / head / embedding / engram uploads and
 * the per-layer driver; the GDN, QSA and MoE rank splits are in qwen4exp_cuda_layer_weights.c.
 * Each upload's bytes go to the die's memory ledger (qwen4exp_cuda_ledger.c). A coded trunk
 * (gguf_ingot.h) decodes each tensor on the dies first (Ingot's kernels, one lane per board),
 * back into the host bytes the paths here read.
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
#include <time.h>

#include "../formats/gguf_dequant.h"
#include "../formats/gguf_ingot.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/core/ingot_error.h"
#include "cuda/ingot_cuda_fc.h"

typedef struct pn_qwen4exp_cuda pn_q4c;

/* A coded trunk's tensors (gguf_ingot.h) by upload phase: the ones outside the layers (embedding,
 * head), and one layer's. */
static bool pick_global(const char *name, void *ctx) {
    (void)ctx;
    return strncmp(name, "blk.", 4) != 0;
}

static bool pick_layer(const char *name, void *ctx) {
    char prefix[24];
    const int n = snprintf(prefix, sizeof(prefix), "blk.%d.", *(const int *)ctx);
    return strncmp(name, prefix, (size_t)n) == 0;
}

/* One die decoding a coded trunk's tensors: Ingot's kernels on it (opened on first use) and
 * what it decoded. */
typedef struct {
    fc_cuda_ctx *ctx;
    ingot_fc *k;
    int off;                    /* the kernels did not load: this lane's tensors go to the CPU */
    uint64_t tensors, bytes, cpu;
    double s;
} pn_q4c_lane;

/* A coded trunk decoding on the dies: one lane per board the model holds (each board has its own
 * PCIe link, so the lanes' copies run at once). */
struct pn_q4c_ingot {
    pn_q4c_lane lane[PN_GGUF_MAX_LANES];
    int device[PN_GGUF_MAX_LANES];
    int lanes;
};

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* pn_gguf_decode_fn: e on the lane's die, copied back to dst. A tensor the kernels do not take
 * (F32, other modes) or the die has no room for goes to the CPU (-INGOT_EUNSUPPORTED). */
static int die_decode(void *ctx, int lane, const ingot_entry *e, const uint8_t *payload,
                      uint64_t size, uint8_t *dst) {
    pn_q4c_lane *l = &((struct pn_q4c_ingot *)ctx)->lane[lane];
    if (!l->off && !l->k && ingot_fc_open(l->ctx, NULL, &l->k) != 0) {
        fprintf(stderr, "qwen4exp cuda: Ingot kernels did not load on lane %d: its tensors "
                        "decode on the CPU\n", lane);
        l->off = 1;
    }
    if (l->off) {
        l->cpu++;
        return -INGOT_EUNSUPPORTED;
    }
    const double t0 = now_s();
    int rc = ingot_fc_decode_to_host(l->k, e, payload, size, dst);
    if (rc == -INGOT_EUNSUPPORTED || rc == -INGOT_ENOMEM) {
        l->cpu++;
        rc = -INGOT_EUNSUPPORTED;
    } else if (!rc) {
        l->tensors++;
        l->bytes += e->source_size;
        l->s += now_s() - t0;
    } else {
        fprintf(stderr, "qwen4exp cuda: '%s' failed on lane %d's die (%s)\n", e->name, lane,
                ingot_error_name(rc));
    }
    return rc;
}

/* A die for the lanes unless one already sits on its board. */
static void lane_add(struct pn_q4c_ingot *d, fc_cuda_ctx *ctx, int device) {
    if (!ctx || d->lanes == PN_GGUF_MAX_LANES)
        return;
    for (int i = 0; i < d->lanes; i++)
        if (d->lane[i].ctx == ctx || fc_cuda_devices_same_board(d->device[i], device) == 1)
            return;
    d->lane[d->lanes].ctx = ctx;
    d->device[d->lanes++] = device;
}

/* After an acquire: give the dies their scratch back (the uploads that follow need the room). */
static void lanes_trim(pn_q4c *g) {
    for (int i = 0; g->ingot && i < g->ingot->lanes; i++)
        ingot_fc_trim(g->ingot->lane[i].k);
}

static size_t raw_row_bytes(const pn_qwen4exp_tensor *t) {
    return pn_gguf_type_size(t->type, (size_t)t->ne[0]);
}

static uint64_t tensor_rows(const pn_qwen4exp_tensor *t) {
    uint64_t rows = 1;
    for (int d = 1; d < t->n_dims; d++)
        rows *= t->ne[d];
    return rows;
}

void pn_q4c_runs_add(pn_q4c_runs *r, uint64_t r0, uint64_t len) {
    if (r->n < PN_Q4C_MAX_RUNS) {
        r->r0[r->n] = r0;
        r->len[r->n] = len;
    }
    r->n++;
}

/* The raw rows of runs, concatenated (malloc'd; NULL on a bad run). */
static uint8_t *gather_rows(const pn_qwen4exp_tensor *t, const pn_q4c_runs *r, uint64_t *rows) {
    const size_t rb = raw_row_bytes(t);
    uint64_t n = 0;
    if (!t->data || r->n > PN_Q4C_MAX_RUNS)
        return NULL;
    for (int i = 0; i < r->n; i++) {
        if (r->r0[i] + r->len[i] > tensor_rows(t))
            return NULL;
        n += r->len[i];
    }
    uint8_t *buf = malloc(rb * (n ? n : 1)), *dst = buf;
    for (int i = 0; buf && i < r->n; i++) {
        memcpy(dst, (const uint8_t *)t->data + r->r0[i] * rb, r->len[i] * rb);
        dst += r->len[i] * rb;
    }
    *rows = n;
    return buf;
}

int pn_q4c_weight_runs(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, const pn_q4c_runs *r,
                       pn_q4c_weight *w, const char *what) {
    uint64_t n = 0;
    memset(w, 0, sizeof(*w));
    uint8_t *src = gather_rows(t, r, &n);
    if (!src) {
        fprintf(stderr, "qwen4exp cuda: %s missing or too short\n", what);
        return -1;
    }
    const int cols = (int)t->ne[0];
    w->type = (int)t->type;
    w->rows = (int)n;
    w->cols = cols;
    if (t->type == GGUF_QUANT_Q8_0) {
        const size_t rb = fc_repack_row_bytes(8, cols);
        uint8_t *rp = rb ? malloc(rb * n) : NULL;
        if (rp && fc_repack_weight(8, src, rp, (long)n, cols) == 0) {
            w->row_stride = (int)rb;
            w->buf = fc_buffer_from_ptr_ctx(ctx, rp, rb * n);
        }
        free(rp);
    } else if (t->type == GGUF_QUANT_BF16 || t->type == GGUF_QUANT_F32) {
        w->row_stride = (int)raw_row_bytes(t);
        w->buf = fc_buffer_from_ptr_ctx(ctx, src, raw_row_bytes(t) * n);
    }
    free(src);
    if (!w->buf)
        fprintf(stderr, "qwen4exp cuda: %s: type %d cols %d upload failed\n", what, (int)t->type, cols);
    return w->buf ? 0 : -1;
}

fc_buffer *pn_q4c_f32_runs(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, const pn_q4c_runs *r,
                           const char *what) {
    uint64_t n = 0;
    uint8_t *src = NULL;
    size_t rb = 0;
    if (t->data && t->type == GGUF_QUANT_F32 && tensor_rows(t) == 1) {
        pn_qwen4exp_tensor flat = *t;   /* a vector ([n] or [n, 1]): one element per row */
        flat.n_dims = 2;
        flat.ne[1] = flat.ne[0];
        flat.ne[0] = 1;
        rb = sizeof(float);
        src = gather_rows(&flat, r, &n);
    } else if (t->data && t->type == GGUF_QUANT_F32) {
        rb = raw_row_bytes(t);
        src = gather_rows(t, r, &n);
    }
    fc_buffer *b = src ? fc_buffer_from_ptr_ctx(ctx, src, rb * n) : NULL;
    free(src);
    if (!b)
        fprintf(stderr, "qwen4exp cuda: %s must be F32 and long enough\n", what);
    return b;
}

void pn_q4c_weight_free(pn_q4c_weight *w) {
    fc_buffer_free(w->buf);
    memset(w, 0, sizeof(*w));
}

int pn_q4c_matvec(fc_cuda_ctx *ctx, const pn_q4c_weight *w, fc_buffer *x, fc_buffer *out) {
    switch (w->type) {
    case GGUF_QUANT_Q8_0:
        fc_matvec_q80_ctx(ctx, w->buf, x, out, w->rows, w->cols, w->row_stride);
        return 0;
    case GGUF_QUANT_BF16:
        if (!fc_matvec_bf16_available_ctx(ctx))
            break;
        fc_matvec_bf16_ctx(ctx, w->buf, x, out, w->rows, w->cols, w->row_stride);
        return 0;
    case GGUF_QUANT_F32:
        fc_matvec_f32_ctx(ctx, w->buf, x, out, w->rows, w->cols, w->row_stride);
        return 0;
    default:
        break;
    }
    fprintf(stderr, "qwen4exp cuda: no matvec for type %d\n", w->type);
    return -1;
}

int pn_q4c_matvec_n(fc_cuda_ctx *ctx, const pn_q4c_weight *w, fc_buffer *x, fc_buffer *out, int n) {
    if (n == 1)
        return pn_q4c_matvec(ctx, w, x, out);
    switch (w->type) {
    case GGUF_QUANT_Q8_0:
        fc_matvec_q80_nx_ctx(ctx, w->buf, x, out, w->rows, w->cols, w->row_stride, n);
        return 0;
    case GGUF_QUANT_BF16:
        if (!fc_matvec_bf16_available_ctx(ctx))
            break;
        fc_matvec_bf16_nx_ctx(ctx, w->buf, x, out, w->rows, w->cols, w->row_stride, n);
        return 0;
    case GGUF_QUANT_F32:
        fc_matvec_f32_nx_ctx(ctx, w->buf, x, out, w->rows, w->cols, w->row_stride, n);
        return 0;
    default:
        break;
    }
    fprintf(stderr, "qwen4exp cuda: no batched matvec for type %d\n", w->type);
    return -1;
}

/* PN_QWEN4_Q80_RUN (read once): 1 the run order, 0 the exact order. */
#ifndef PN_Q4C_Q80_RUN_DEFAULT
#define PN_Q4C_Q80_RUN_DEFAULT 0
#endif
void pn_q4c_q80_run_apply(pn_q4c *g) {
    static int want = -1;
    if (want < 0) {
        const char *e = getenv("PN_QWEN4_Q80_RUN");
        want = e && e[0] ? e[0] == '1' : PN_Q4C_Q80_RUN_DEFAULT;
    }
    const int on = want && !pn_q4c_mk_on(g);
    int ok = 1;
    for (int s = 0; s < g->n_stage; s++)
        for (int p = 0; p < g->n_rank; p++)
            ok &= fc_cuda_set_q80_run(g->die[s][p].ctx, on) == 0;
    for (int i = 0; i < g->n_shard; i++)
        if (g->shard[i].own_ctx)
            ok &= fc_cuda_set_q80_run(g->shard[i].ctx, on) == 0;
    if (!ok)   /* a PTX without the run kernels: every context keeps the exact order */
        for (int s = 0; s < g->n_stage; s++)
            for (int p = 0; p < g->n_rank; p++)
                fc_cuda_set_q80_run(g->die[s][p].ctx, 0);
    for (int i = 0; !ok && i < g->n_shard; i++)
        if (g->shard[i].own_ctx)
            fc_cuda_set_q80_run(g->shard[i].ctx, 0);
    static int said = 0;
    if (!said++)
        fprintf(stderr, "qwen4exp cuda: Q8_0 matvecs in the %s order\n", on && ok ? "run" : "exact");
}

/* One launch for 2-4 Q8_0 weights of one x: one token (fc_matvec_q80_multi_ctx), or two token rows
 * (fc_matvec_q80_multi_nx_ctx: the batched step's 2-row groups at 3-4 seats; PN_QWEN4_MULTI2=0
 * launches those parts one by one). Each output has its own launch's bits.
 * PN_Q4_MULTI_RED (test-only red proof, never set in a shipped build): 1 leaves the first part's
 * last row unwritten in the one-launch form (it keeps the previous token's value); 2 the same in the
 * 2-row form only. */
#ifndef PN_Q4_MULTI_RED
#define PN_Q4_MULTI_RED 0
#endif
int pn_q4c_matvec_parts(const pn_q4c *g, fc_cuda_ctx *ctx, int np, const pn_q4c_weight *const *w,
                        fc_buffer *x, fc_buffer *const *out, int n) {
    static int on = -1, on2 = -1;
    if (on < 0) {
        const char *e = getenv("PN_QWEN4_MULTI"), *e2 = getenv("PN_QWEN4_MULTI2");
        on = !(e && e[0] == '0');
        on2 = on && !(e2 && e2[0] == '0');
    }
    int one = ((on && n == 1) || (on2 && n == 2)) && np >= 2 && np <= FC_MATVEC_Q80_MULTI &&
              !pn_q4c_mk_on(g);
    for (int i = 0; one && i < np; i++)
        one = w[i]->type == GGUF_QUANT_Q8_0 && w[i]->cols == w[0]->cols;
    if (one) {
        fc_buffer *wb[FC_MATVEC_Q80_MULTI], *ob[FC_MATVEC_Q80_MULTI];
        int rows[FC_MATVEC_Q80_MULTI], stride[FC_MATVEC_Q80_MULTI];
        for (int i = 0; i < np; i++) {
            wb[i] = w[i]->buf;
            ob[i] = out[i];
            rows[i] = w[i]->rows - ((PN_Q4_MULTI_RED == 1 || (PN_Q4_MULTI_RED == 2 && n == 2)) && i == 0 &&
                                    w[i]->rows > 1);
            stride[i] = w[i]->row_stride;
        }
        if ((n == 1 ? fc_matvec_q80_multi_ctx(ctx, np, wb, ob, rows, stride, x, w[0]->cols)
                    : fc_matvec_q80_multi_nx_ctx(ctx, np, wb, ob, rows, stride, x, w[0]->cols, n)) == 0)
            return 0;
    }
    for (int i = 0; i < np; i++)
        if (pn_q4c_matvec_n(ctx, w[i], x, out[i], n) != 0)
            return -1;
    return 0;
}

/* An F32 vector of exactly n floats. */
static fc_buffer *vec_f32(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, uint64_t n, const char *what) {
    if (!t->data || t->type != GGUF_QUANT_F32 || tensor_rows(t) * t->ne[0] != n) {
        fprintf(stderr, "qwen4exp cuda: %s must be F32 [%llu]\n", what, (unsigned long long)n);
        return NULL;
    }
    return fc_buffer_from_ptr_ctx(ctx, t->data, n * sizeof(float));
}

/* GGUF rows as the HC kernels read them: BF16 / F32 as stored, Q8_0 as stored when q8 (the
 * Q8_0 kernels) or in the lanes layout when lanes, else widened to F32. */
static fc_buffer *hc_rows(fc_cuda_ctx *ctx, const pn_qwen4exp_tensor *t, int q8, int lanes,
                          int *type, int *stride) {
    const size_t rows = (size_t)tensor_rows(t), cols = (size_t)t->ne[0];
    if (q8 && lanes && t->type == GGUF_QUANT_Q8_0) {
        const size_t rb = raw_row_bytes(t);
        unsigned char *packed = malloc(rb * rows);
        fc_buffer *b = NULL;
        if (packed && fc_hc_q8l_pack(t->data, packed, rows, cols, rb) == 0)
            b = fc_buffer_from_ptr_ctx(ctx, packed, rb * rows);
        free(packed);
        *type = FC_HC_WTYPE_Q8_0_LANES;
        *stride = (int)rb;
        return b;
    }
    if (t->type == GGUF_QUANT_BF16 || t->type == GGUF_QUANT_F32 ||
        (q8 && t->type == GGUF_QUANT_Q8_0)) {
        *type = (int)t->type;
        *stride = (int)raw_row_bytes(t);
        return fc_buffer_from_ptr_ctx(ctx, t->data, raw_row_bytes(t) * rows);
    }
    float *wide = malloc(rows * cols * sizeof(float));
    if (!wide || pn_dequantize(t->data, wide, rows * cols, t->type) != 0) {
        free(wide);
        return NULL;
    }
    *type = GGUF_QUANT_F32;
    *stride = (int)(cols * sizeof(float));
    fc_buffer *b = fc_buffer_from_ptr_ctx(ctx, wide, rows * cols * sizeof(float));
    free(wide);
    return b;
}

/* PN_QWEN4_HC_LANES=0: Q8_0 mixers keep GGUF rows (the A/B arm); default on. */
static int hc_lanes_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("PN_QWEN4_HC_LANES");
        on = !(e && strcmp(e, "0") == 0);
    }
    return on;
}

/* Rows the lanes layout takes: whole groups of 128 weights, strides aligned to its code loads
 * (foundry fc_cuda.h FC_HC_WTYPE_Q8_0_LANES: 16 bytes for rows of a multiple of 512 weights, 8
 * for 256, 4 for 128). */
static int hc_lanes_rows(const pn_qwen4exp_tensor *t) {
    const uint64_t c = t->ne[0], al = c % 512 == 0 ? 16 : c % 256 == 0 ? 8 : 4;
    return c % 128 == 0 && raw_row_bytes(t) % al == 0;
}

/* One mixer; the merged [D ; J] becomes down + an inject view at row low_rank. The mixer's
 * matrices share one type, so Q8_0 stays Q8_0 only when all of them are Q8_0. */
static int hc_upload(fc_cuda_ctx *ctx, const pn_qwen4exp_hc_weights *w, int low_rank, int widen,
                     pn_q4c_hc *d) {
    memset(d, 0, sizeof(*d));
    const pn_qwen4exp_tensor *down = w->down_inject ? w->down_inject : w->down;
    int dt = 0, ds = 0, ut = 0, us = 0, jt = 0, js = 0;
    if (!w->norm || !w->norm->data || !w->up || !w->up->data || !down || !down->data)
        return -1;
    const int q8 = !widen && fc_hc_q80_available_ctx(ctx) && down->type == GGUF_QUANT_Q8_0 &&
                   w->up->type == GGUF_QUANT_Q8_0 &&
                   (!w->inject || w->inject->type == GGUF_QUANT_Q8_0);
    const int lanes = q8 && hc_lanes_on() && fc_hc_q8l_available_ctx(ctx) &&
                      hc_lanes_rows(down) && hc_lanes_rows(w->up) &&
                      (!w->inject || hc_lanes_rows(w->inject));
    d->gamma = vec_f32(ctx, w->norm, (uint64_t)w->norm->ne[0], "hc norm");
    d->down = hc_rows(ctx, down, q8, lanes, &dt, &ds);
    d->up = hc_rows(ctx, w->up, q8, lanes, &ut, &us);
    if (w->down_inject && d->down)
        d->inj_view = fc_buffer_offset_view(d->down, (size_t)low_rank * (size_t)ds);
    else if (w->inject)
        d->inject = hc_rows(ctx, w->inject, q8, lanes, &jt, &js);
    if (!d->gamma || !d->down || !d->up || ut != dt || (w->inject && (!d->inject || jt != dt)) ||
        (w->down_inject && !d->inj_view)) {
        fprintf(stderr, "qwen4exp cuda: hc mixer upload failed (types %d/%d/%d)\n", dt, ut, jt);
        return -1;
    }
    d->w = (fc_hc_weights){ d->gamma, d->down, d->inj_view ? d->inj_view : d->inject, d->up,
                            dt, ds, us };
    return 0;
}

static void hc_free(pn_q4c_hc *d) {
    fc_buffer_free_view(d->inj_view);
    fc_buffer_free(d->gamma);
    fc_buffer_free(d->down);
    fc_buffer_free(d->inject);
    fc_buffer_free(d->up);
    memset(d, 0, sizeof(*d));
}

static pn_qwen4exp_hc_weights layer_hc(const pn_qwen4exp_layer *l, int ffn) {
    const pn_qwen4exp_tensor *dj = ffn ? &l->hc_ffn_down_inject : &l->hc_attn_down_inject;
    const pn_qwen4exp_tensor *d = ffn ? &l->hc_ffn_down : &l->hc_attn_down;
    const pn_qwen4exp_tensor *j = ffn ? &l->hc_ffn_inject : &l->hc_attn_inject;
    pn_qwen4exp_hc_weights w = { ffn ? &l->hc_ffn_norm : &l->hc_attn_norm,
                                 ffn ? &l->hc_ffn_up : &l->hc_attn_up,
                                 dj->data ? dj : NULL, d->data ? d : NULL, j->data ? j : NULL };
    return w;
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* The PLE layer in foundry's layout ([ple_key ; ple_value] stacked and repacked, conv taps
 * widened to f32). */
static int ple_upload(fc_cuda_ctx *ctx, const pn_qwen4exp_model *m, pn_q4c_ple *d) {
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = &m->layers[hp->ple_layer];
    const int e = hp->n_embd, hcd = hp->hc_count * e, kv_rows = hcd + e;
    const size_t raw_row = pn_gguf_type_size(GGUF_QUANT_Q8_0, (size_t)e);
    const size_t rp_row = fc_repack_row_bytes(8, e), taps = (size_t)hcd * 4;
    if (l->ple_key.type != GGUF_QUANT_Q8_0 || l->ple_value.type != GGUF_QUANT_Q8_0 ||
        m->engram.type != GGUF_QUANT_Q8_0 || hp->ple_conv_kernel != 4 || rp_row == 0 ||
        (l->ple_conv1d.type != GGUF_QUANT_BF16 && l->ple_conv1d.type != GGUF_QUANT_F32)) {
        fprintf(stderr, "qwen4exp cuda: PLE weights must be Q8_0 (key, value, engram) + BF16/F32 conv\n");
        return -1;
    }
    uint8_t *raw = malloc(raw_row * (size_t)kv_rows), *rp = malloc(rp_row * (size_t)kv_rows);
    float *conv = malloc(taps * sizeof(float));
    int rc = -1;
    if (raw && rp && conv) {
        memcpy(raw, l->ple_key.data, raw_row * (size_t)hcd);
        memcpy(raw + raw_row * (size_t)hcd, l->ple_value.data, raw_row * (size_t)e);
        for (size_t i = 0; i < taps; i++)
            conv[i] = l->ple_conv1d.type == GGUF_QUANT_F32
                          ? ((const float *)l->ple_conv1d.data)[i]
                          : bf16_to_f32(((const uint16_t *)l->ple_conv1d.data)[i]);
        rc = fc_repack_weight(8, raw, rp, kv_rows, e);
    }
    d->w.kv = rc == 0 ? fc_buffer_from_ptr_ctx(ctx, rp, rp_row * (size_t)kv_rows) : NULL;
    d->w.conv = conv ? fc_buffer_from_ptr_ctx(ctx, conv, taps * sizeof(float)) : NULL;
    free(raw);
    free(rp);
    free(conv);
    d->w.norm_key = vec_f32(ctx, &l->ple_norm_key, (uint64_t)hcd, "ple_norm_key");
    d->w.norm_query = vec_f32(ctx, &l->ple_norm_query, (uint64_t)hcd, "ple_norm_query");
    d->w.norm_conv = vec_f32(ctx, &l->ple_norm_conv, (uint64_t)hcd, "ple_norm_conv");
    d->w.hc = hp->hc_count;
    d->w.n_embd = e;
    d->w.eps = hp->rms_eps;
    return d->w.kv && d->w.conv && d->w.norm_key && d->w.norm_query && d->w.norm_conv ? 0 : -1;
}

static void ple_free(pn_q4c_ple *d) {
    fc_buffer_free(d->w.kv);
    fc_buffer_free(d->w.conv);
    fc_buffer_free(d->w.norm_key);
    fc_buffer_free(d->w.norm_query);
    fc_buffer_free(d->w.norm_conv);
    memset(d, 0, sizeof(*d));
}

/* A coded shard's checkpoints (PN_QWEN4_PLE_CKPT=N: every N rows, 0: none; default 4): each
 * group decoded once at load, its decoder state kept every N rows, so a gathered row decodes at
 * most N rows of its group, not up to all 16 (the gather is on stage 0's path at one seat). The
 * same chain from the same state: the same bytes. No room on the die: the gather runs without
 * them. 0, or -1 for a corrupt stream. */
static int shard_ckpt(pn_q4c_shard *sh, int nblk) {
    const char *e = getenv("PN_QWEN4_PLE_CKPT");
    const unsigned int every = e ? (unsigned int)atoi(e) : 4u;
    const unsigned long long rows = sh->row_end - sh->row_begin;
    const size_t bytes = fc_q80r_ckpt_bytes(&sh->q80r, rows, every);
    if (!bytes || !fc_q80r_ckpt_available_ctx(sh->ctx))
        return 0;
    const int zero = 0;
    int flag = 1;
    fc_buffer *ck = fc_buffer_alloc_ctx(sh->ctx, bytes);
    fc_buffer *err = fc_buffer_from_ptr_ctx(sh->ctx, &zero, sizeof(zero));
    int rc = ck && err ? fc_q80r_ckpt_build_ctx(sh->ctx, &sh->q80r, rows, every, nblk, ck, err) : 1;
    if (rc == 0) {
        fc_sync_ctx(sh->ctx);
        fc_buffer_to_cpu_n(err, &flag, sizeof(flag));
    }
    fc_buffer_free(err);
    if (rc == 0 && flag == 0) {
        sh->q80r.ckpt = ck;
        sh->q80r.ckpt_every = every;
        return 0;
    }
    fc_buffer_free(ck);
    if (rc == 0) {
        fprintf(stderr, "qwen4exp cuda: engram shard rows %llu..%llu: a corrupt coded stream\n",
                (unsigned long long)sh->row_begin, (unsigned long long)sh->row_end);
        return -1;
    }
    fprintf(stderr, "qwen4exp cuda: engram shard: no room for %zu MiB of row checkpoints; "
            "rows decode from their group's start\n", bytes >> 20);
    return 0;
}

/* A coded engram shard on its die: the block area of its coded blocks (offsets rebased to its
 * first block, then the blocks, from the .ingot mapping), the table image and the checkpoints. */
static int shard_upload_coded(pn_q4c_shard *sh, const struct ingot_qrow_reader *r,
                              const uint8_t *image, int nblk) {
    uint64_t blocks = 0;
    const uint8_t *area = ingot_qrow_reader_area(r, &blocks);
    const uint64_t rpb = ingot_qrow_reader_rows_per_block(r);
    const uint64_t b0 = sh->row_begin / rpb, b1 = (sh->row_end + rpb - 1) / rpb, nb = b1 - b0;
    const uint64_t lo = ingot_load_u64(area + 8 * b0), hi = ingot_load_u64(area + 8 * b1);
    uint64_t *off = malloc((size_t)(nb + 1) * sizeof(*off));
    if (!off || sh->row_begin % rpb) {
        free(off);
        return -1;
    }
    for (uint64_t k = 0; k <= nb; k++)
        off[k] = ingot_load_u64(area + 8 * (b0 + k)) - lo;
    sh->table = fc_buffer_alloc_ctx(sh->ctx, (size_t)(8 * (nb + 1) + (hi - lo)));
    sh->image = fc_buffer_from_ptr_ctx(sh->ctx, image, INGOT_Q8_ROW_IMAGE_BYTES);
    if (sh->table) {
        fc_buffer_from_cpu_at(sh->table, 0, off, (size_t)(8 * (nb + 1)));
        fc_buffer_from_cpu_at(sh->table, (size_t)(8 * (nb + 1)), area + 8 * (blocks + 1) + lo,
                              (size_t)(hi - lo));
    }
    free(off);
    sh->q80r = (fc_q80r_shard){sh->table, nb, sh->image, rpb, ingot_qrow_reader_group_rows(r),
                               NULL, 0};
    return sh->table && sh->image ? shard_ckpt(sh, nblk) : -1;
}

/* Each shard's rows of the engram table on the shard's die: raw Q8_0 rows, or (an .ingot
 * engram) its coded blocks, decoded per gathered row. */
int pn_q4c_shards_upload(pn_q4c *g) {
    const pn_qwen4exp_tensor *t = &g->m->engram;
    const size_t rb = raw_row_bytes(t);
    uint8_t *image = t->coded ? malloc(INGOT_Q8_ROW_IMAGE_BYTES) : NULL;
    if (t->coded && (!image || ingot_q8_row_image(t->coded, image) != 0 ||
                     !fc_ple_q80r_available_ctx(g->shard[0].ctx))) {
        fprintf(stderr, "qwen4exp cuda: the coded engram needs the row access kernels\n");
        free(image);
        return -1;
    }
    int rc = 0;
    for (int s = 0; !rc && s < g->n_shard; s++) {
        pn_q4c_shard *sh = &g->shard[s];
        const size_t mark = pn_q4c_ledger_mark(sh->ctx);
        if (t->coded) {
            rc = shard_upload_coded(sh, t->coded, image, g->m->hp.ple_head_dim / 32);
        } else {
            sh->table = fc_buffer_from_ptr_ctx(sh->ctx,
                                               (const uint8_t *)t->data + sh->row_begin * rb,
                                               (sh->row_end - sh->row_begin) * rb);
            rc = sh->table ? 0 : -1;
        }
        pn_q4c_ledger_add(g, sh->ctx, PN_Q4C_MEM_ENGRAM, mark);
    }
    free(image);
    return rc;
}

/* Probe: PN_QWEN4_WKEEP="il:p" keeps that layer-rank's grouped expert bytes as uploaded (read back
 * at once), for pn_qwen4exp_cuda_expert_check. */
static void experts_keep(pn_q4c_moe *d, fc_cuda_ctx *ctx, int p, int il) {
    const char *e = getenv("PN_QWEN4_WKEEP");
    int ki = -1, kp = -1;
    if (!e || sscanf(e, "%d:%d", &ki, &kp) != 2 || ki != il || kp != p || !d->grouped)
        return;
    fc_buffer *b[3] = { d->gate_all, d->up_all, d->down_all };
    fc_sync_ctx(ctx);
    for (int i = 0; i < 3; i++)
        if ((d->keep[i] = malloc(fc_buffer_size(b[i]) ? fc_buffer_size(b[i]) : 1)) != NULL)
            fc_buffer_to_cpu_n(b[i], d->keep[i], fc_buffer_size(b[i]));
}

/* Layer il (the MTP block at n_layer) on rank p: both HC mixers whole, the block and the MoE as
 * the rank's split. */
static int layer_upload(pn_q4c *g, int p, int il) {
    const pn_qwen4exp_hparams *hp = &g->m->hp;
    const pn_qwen4exp_layer *l = pn_qwen4exp_block(g->m, il);
    pn_q4c_layer *d = &g->layers[p][il];
    const pn_qwen4exp_hc_weights wa = layer_hc(l, 0), wf = layer_hc(l, 1);
    d->ctx = g->die[pn_q4c_stage_of(g, il)][p].ctx;
    size_t mark = pn_q4c_ledger_mark(d->ctx);
    if (hc_upload(d->ctx, &wa, hp->hc_low_rank, g->hc_widen, &d->hc_attn) != 0 ||
        hc_upload(d->ctx, &wf, hp->hc_low_rank, g->hc_widen, &d->hc_ffn) != 0)
        return -1;
    pn_q4c_ledger_add(g, d->ctx, PN_Q4C_MEM_HC, mark);
    mark = pn_q4c_ledger_mark(d->ctx);
    const int rc = hp->is_recurrent[il] ? pn_q4c_gdn_upload(g, d->ctx, p, il, &d->gdn)
                                        : pn_q4c_qsa_upload(g, d->ctx, p, il, &d->qsa);
    if (rc != 0)
        return -1;
    pn_q4c_ledger_add(g, d->ctx, PN_Q4C_MEM_BLOCK, mark);
    mark = pn_q4c_ledger_mark(d->ctx);
    if (pn_q4c_moe_upload(g, d->ctx, p, il, &d->moe) != 0)
        return -1;
    pn_q4c_ledger_add(g, d->ctx, PN_Q4C_MEM_MOE, mark);
    experts_keep(&d->moe, d->ctx, p, il);
    return 0;
}

/* The head on each rank of the last stage: the mixer whole, the rank's lm_head rows (on the
 * engram dies instead with side). */
static int head_upload(pn_q4c *g) {
    const pn_qwen4exp_model *m = g->m;
    const pn_qwen4exp_hc_weights head = { &m->output_hc_norm, &m->output_hc_up, NULL,
                                          &m->output_hc_down, NULL };
    for (int p = 0; p < g->n_rank; p++) {
        fc_cuda_ctx *c = g->die[g->n_stage - 1][p].ctx;
        const size_t mark = pn_q4c_ledger_mark(c);
        pn_q4c_runs r = { 0 };
        pn_q4c_runs_add(&r, (uint64_t)g->loc[p].vocab0, (uint64_t)g->loc[p].vocab);
        if ((!g->side && pn_q4c_weight_runs(c, &m->output, &r, &g->lm_head[p], "output") != 0) ||
            hc_upload(c, &head, m->hp.hc_low_rank, g->hc_widen, &g->head[p]) != 0)
            return -1;
        pn_q4c_ledger_add(g, c, PN_Q4C_MEM_HEAD, mark);
    }
    return 0;
}

int pn_q4c_weights_upload(pn_q4c *g) {
    const pn_qwen4exp_model *m = g->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    if (m->token_embd.type != GGUF_QUANT_Q8_0) {
        fprintf(stderr, "qwen4exp cuda: token_embd must be Q8_0 (on-die row gather)\n");
        return -1;
    }
    if (!g->side) {
        const size_t mark = pn_q4c_ledger_mark(g->die[0][0].ctx);
        g->embd = fc_buffer_from_ptr_ctx(g->die[0][0].ctx, m->token_embd.data,
                                         raw_row_bytes(&m->token_embd) * (size_t)hp->n_vocab);
        if (!g->embd)
            return -1;
        pn_q4c_ledger_add(g, g->die[0][0].ctx, PN_Q4C_MEM_EMBD, mark);
    }
    if (head_upload(g) != 0)
        return -1;
    for (int p = 0; hp->ple_layer >= 0 && p < g->n_rank; p++) {
        fc_cuda_ctx *c = g->die[g->ple_stage][p].ctx;
        const size_t mark = pn_q4c_ledger_mark(c);
        if (ple_upload(c, m, &g->ple[p]) != 0)
            return -1;
        pn_q4c_ledger_add(g, c, PN_Q4C_MEM_PLE, mark);
    }
    if (hp->ple_layer >= 0 && !pn_q4c_engram_on_trunk(g) && pn_q4c_shards_upload(g) != 0)
        return -1;   /* on the trunk dies: pn_q4c_engram_trunk_upload, after the scratch */
    /* Layer by layer, every rank's share of it: a coded trunk decodes each layer once and
     * holds one layer in host memory (each die still receives its layers in order). */
    for (int il = 0; il < hp->n_layer; il++) {
        if (pn_gguf_acquire(m->trunk_file, pick_layer, &il, 0) != 0)
            return -1;
        lanes_trim(g);
        for (int p = 0; p < g->n_rank; p++)
            if (layer_upload(g, p, il) != 0) {
                fprintf(stderr, "qwen4exp cuda: layer %d rank %d upload failed\n", il, p);
                return -1;
            }
        if (il != hp->ple_layer)
            pn_gguf_release(m->trunk_file, pick_layer, &il);
    }
    return 0;
}

int pn_q4c_trunk_acquire(pn_q4c *g) {
    int il = g->m->hp.ple_layer;
    pn_gguf_file *f = g->m->trunk_file;
    const char *mode = getenv("PN_INGOT_DECODE");
    if (pn_gguf_is_coded(f) && !(mode && strcmp(mode, "cpu") == 0)) {
        struct pn_q4c_ingot *d = calloc(1, sizeof(*d));
        if (!d)
            return -1;
        for (int s = 0; s < g->n_stage; s++)
            for (int p = 0; p < g->n_rank; p++)
                lane_add(d, g->die[s][p].ctx, g->die[s][p].device);
        for (int i = 0; i < g->n_shard; i++)
            lane_add(d, g->shard[i].ctx, g->shard[i].device);
        if (d->lanes) {
            g->ingot = d;
            pn_gguf_set_decoder(f, die_decode, d, d->lanes);
        } else {
            free(d);
        }
    }
    const int rc = pn_gguf_acquire(f, pick_global, NULL, 0) != 0 ||
                   (il >= 0 && pn_gguf_acquire(f, pick_layer, &il, 0) != 0);
    lanes_trim(g);
    return rc ? -1 : 0;
}

void pn_q4c_trunk_release(pn_q4c *g) {
    pn_gguf_release(g->m->trunk_file, NULL, NULL);
    pn_gguf_release(g->m->engram_file, NULL, NULL);   /* a GGUF engram shard: its rows are on the dies */
    struct pn_q4c_ingot *d = g->ingot;
    if (!d)
        return;
    pn_gguf_set_decoder(g->m->trunk_file, NULL, NULL, 0);
    uint64_t tensors = 0, bytes = 0, cpu = 0;
    for (int i = 0; i < d->lanes; i++) {
        const pn_q4c_lane *l = &d->lane[i];
        ingot_fc_stats st = {0};
        ingot_fc_get_stats(l->k, &st);
        fprintf(stderr, "qwen4exp cuda: trunk decode lane %d (device %d): %llu tensors, %.2f GB in "
                        "%.1f s (build %.1f, put %.1f, kernel %.1f, get %.1f s)\n",
                i, d->device[i], (unsigned long long)l->tensors, l->bytes / 1e9, l->s, st.build_s,
                st.put_s, st.kernel_s, st.get_s);
        tensors += l->tensors;
        bytes += l->bytes;
        cpu += l->cpu;
        ingot_fc_close(l->k);
    }
    fprintf(stderr, "qwen4exp cuda: trunk decoded on the dies: %llu tensors, %.2f GB on %d lanes; "
                    "%llu tensors on the CPU\n",
            (unsigned long long)tensors, bytes / 1e9, d->lanes, (unsigned long long)cpu);
    free(d);
    g->ingot = NULL;
}

/* The MTP file's block tensors (blk.<n_layer>.*): its embedding / lm_head copy is the trunk's. */
static bool pick_mtp_block(const char *name, void *ctx) {
    char pre[32];
    snprintf(pre, sizeof(pre), "blk.%d.", *(const int *)ctx);
    return strncmp(name, pre, strlen(pre)) == 0;
}

int pn_q4c_mtp_weights_upload(pn_q4c *g) {
    const pn_qwen4exp_model *m = g->m;
    const pn_qwen4exp_hparams *hp = &m->hp;
    const pn_qwen4exp_layer *l = &m->mtp;
    const pn_qwen4exp_hc_weights head = { &l->hc_head_norm, &l->hc_head_up, NULL, &l->hc_head_down,
                                          NULL };
    int il = hp->n_layer, rc = 0;
    pn_gguf_file *f = m->mtp_file;
    const size_t hcd = (size_t)hp->hc_count * (size_t)hp->n_embd, rows = (size_t)g->rows;
    if (!l->hnorm.data || l->hnorm.type != GGUF_QUANT_F32 || l->hnorm.ne[0] * (l->hnorm.n_dims > 1 ? l->hnorm.ne[1] : 1) != hcd) {
        fprintf(stderr, "qwen4exp cuda: MTP hnorm is not f32 [%zu]\n", hcd);
        return -1;
    }
    float *tiled = malloc(rows * hcd * sizeof(float));   /* hnorm repeated for every pass row */
    if (!tiled || (f && pn_gguf_is_coded(f) && pn_gguf_acquire(f, pick_mtp_block, &il, 0) != 0)) {
        free(tiled);
        return -1;
    }
    for (size_t t = 0; t < rows; t++)
        memcpy(tiled + t * hcd, l->hnorm.data, hcd * sizeof(float));
    for (int p = 0; p < g->n_rank && rc == 0; p++) {
        fc_cuda_ctx *c = g->die[g->n_stage][p].ctx;
        pn_q4c_runs r = { 0 };
        pn_q4c_runs_add(&r, 0, tensor_rows(&l->eh_proj));
        pn_q4c_runs v = { 0 };
        pn_q4c_runs_add(&v, 0, (uint64_t)hp->n_embd);
        if (layer_upload(g, p, il) != 0) {
            rc = -1;
            break;
        }
        const size_t mark = pn_q4c_ledger_mark(c);
        rc = pn_q4c_weight_runs(c, &l->eh_proj, &r, &g->mtp_eh[p], "mtp eh_proj") ||
             hc_upload(c, &head, hp->hc_low_rank, g->hc_widen, &g->mtp_head[p]) ||
             !(g->mtp_enorm[p] = pn_q4c_f32_runs(c, &l->enorm, &v, "mtp enorm")) ||
             !(g->mtp_hnorm[p] = fc_buffer_from_ptr_ctx(c, tiled, rows * hcd * sizeof(float))) ? -1 : 0;
        pn_q4c_ledger_add(g, c, PN_Q4C_MEM_HEAD, mark);
    }
    free(tiled);
    if (f && pn_gguf_is_coded(f))
        pn_gguf_release(f, pick_mtp_block, &il);
    if (rc != 0)
        fprintf(stderr, "qwen4exp cuda: MTP block upload failed\n");
    return rc;
}

void pn_q4c_mtp_weights_free(pn_q4c *g) {
    for (int p = 0; p < PN_Q4C_MAX_RANK; p++) {
        hc_free(&g->mtp_head[p]);
        pn_q4c_weight_free(&g->mtp_eh[p]);
        fc_buffer_free(g->mtp_enorm[p]);
        fc_buffer_free(g->mtp_hnorm[p]);
        g->mtp_enorm[p] = g->mtp_hnorm[p] = NULL;
    }
}

void pn_q4c_weights_free(pn_q4c *g) {
    for (int p = 0; p < PN_Q4C_MAX_RANK; p++) {
        for (int il = 0; g->layers[p] && il < g->m->hp.n_layer + g->mtp; il++) {
            pn_q4c_layer *d = &g->layers[p][il];
            hc_free(&d->hc_attn);
            hc_free(&d->hc_ffn);
            pn_q4c_gdn_free(&d->gdn);
            pn_q4c_qsa_free(&d->qsa);
            pn_q4c_moe_free(&d->moe, g->m->hp.n_expert);
        }
        hc_free(&g->head[p]);
        ple_free(&g->ple[p]);
        pn_q4c_weight_free(&g->lm_head[p]);
    }
    for (int s = 0; s < g->n_shard; s++) {
        fc_buffer_free(g->shard[s].table);
        fc_buffer_free(g->shard[s].image);
        fc_buffer_free(g->shard[s].q80r.ckpt);
        g->shard[s].table = NULL;
        g->shard[s].image = NULL;
        g->shard[s].q80r.ckpt = NULL;
    }
    fc_buffer_free(g->embd);
    g->embd = NULL;
}

#endif /* USE_CUDA */
