/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file llama_forward_cuda.c
 * @brief Single-die GPU forward for the plain-Llama arch (MiniCPM5, Llama-3).
 *
 * Runs the compute-heavy parts of pn_llama_forward on the GPU — token embedding
 * lookup, per-layer RMSNorm, Q/K/V/O projections, SwiGLU dense FFN and the LM
 * head — via Foundry's fc_* CUDA kernels with GPU-resident weights (llama_cuda_weights.c;
 * the upload format is pn_llama_gpu_format).
 *
 * Attention has two arms (llama_cuda_internal.h). Qwen3 runs it ON THE DIE
 * (llama_cuda_attn.c: fp32 device KV, fused q/k-norm + RoPE, split flash decode, a CUDA
 * graph per decode step; llama_cuda_prefill.c: batched flash prefill). Every other model,
 * and PN_LLAMA_CUDA_HOST_ATTN=1, keeps the HOST arm below: the small Q/K/V vectors are
 * read back, rotated and attended on the host (fp32 KV cache), bit-identical to the CPU
 * oracle (pn_llama_forward), and the attention output is uploaded for the output
 * projection.
 *
 * Scope: non-MoE softmax-attention Llama-family models on ONE die. MoE and the
 * F32-legacy path fall back to the CPU forward (the loader never selects this
 * forward for them).
 *
 * @status Host arm validated against the CPU oracle by temp-0 logit parity; the on-die
 *         arm by tests/test_llama_cuda_dense.c (greedy tokens vs the CPU forward).
 * @issues None
 * @todo None
 */

#include "llama.h"
#include "llama_cuda_internal.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <sys/mman.h>
#include <unistd.h>

#include "../accel/simd.h"
#include "../core/engine.h"
#include "../core/load_guard.h"
#include "../core/qweight.h"
/* Foundry headers resolve through -I$(FOUNDRY), NOT a hardcoded ../../foundry:
 * relative to this file that path is Pantheon/foundry, which exists only where
 * someone has made the in-tree symlink. The K80 test machine builds against the sibling
 * checkout (../foundry) and this was the one file that could not build there. */
#include "cuda/fc_cuda.h"
#include "tensor/tensor.h"
#include "../formats/gguf.h"
#include "../formats/gguf_ingot.h"

#ifdef USE_CUDA

/* True if every quantized weight of a layer became device-resident (so the
 * layer runs fully on the GPU with no per-op host round-trip). */
static int layer_weight_ok(const llama_gpu_weight *w)
{
    /* A zero-row weight (absent, e.g. MoE gate/up/down on a dense model) is fine
     * — it is simply never used. A present weight must have device bytes. */
    return w->rows == 0 || w->bytes != NULL;
}

/* ============================================================
 * Upload / teardown
 * ============================================================ */

/* Drop the quantized-weight page cache after the GPU upload. Once every weight
 * is device-resident the host mmap of the quant bytes is dead for the GPU path,
 * but on the 8 GB host that page cache is exactly what drains MemAvailable and
 * trips admission. Advise the kernel to drop it (mirror of qwen35moe's
 * gpu_drop_weight_pages so the dense path gets the same reclaim). Safe: the
 * mapping is MAP_PRIVATE + PROT_READ, so a rare host-fallback matvec (exotic
 * quant with no kernel) re-faults the clean pages straight from the file —
 * correct, just slow. The F32 tok_embd/norms are separate heap copies (NOT in
 * this mmap), so they are untouched. Default-ON (the GPU-resident design) since
 * the host-RAM win + decode-neutrality were validated on a K80 host 2026-07-24 on the
 * MoE path; opt OUT with QWEN35_DROP_WEIGHTS=0 for host-fallback debugging. */
static void llama_gpu_drop_weight_pages(const pn_model *model)
{
    const char *e = getenv("QWEN35_DROP_WEIGHTS");
    if (e && e[0] == '0')
        return;
    const pn_llama_qweights *qw = (const pn_llama_qweights *)model->weights;
    if (!qw)
        return;
    pn_gguf_file *gf = qw->gguf;
    /* A coded GGUF (.ingot) decodes into anonymous memory: DONTNEED would zero the tensors
     * still acquired (the audio tower, read after this upload). The upload released each
     * layer instead. */
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 4   /* red: a coded file dropped too */
    if (!gf || !gf->data || gf->data_size == 0)
        return;
#else
    if (!gf || !gf->data || gf->data_size == 0 || pn_gguf_is_coded(gf))
        return;
#endif
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0)
        return;
    uintptr_t ds = (uintptr_t)gf->data;
    uintptr_t start = (ds + (uintptr_t)pg - 1) & ~((uintptr_t)pg - 1); /* page-align up */
    uintptr_t end = ds + gf->data_size;
    if (end <= start)
        return;
    size_t len = (size_t)(end - start) & ~((size_t)pg - 1); /* whole pages only */
    if (len == 0)
        return;
    if (madvise((void *)start, len, MADV_DONTNEED) == 0)
        fprintf(stderr, "llama: dropped %llu MiB host weight page cache "
                "(MADV_DONTNEED; weights resident in VRAM)\n",
                (unsigned long long)(len >> 20));
    else
        fprintf(stderr, "llama: MADV_DONTNEED on weight pages failed "
                "(errno %d); host cache not dropped\n", errno);
}

/* qw->embd_row: token's row of the tied head on the die, which holds token_embd's values as stored. */
static int gpu_embd_row(void *ctx, uint32_t token, float *out)
{
    pn_llama_gpu *g = ctx;
#if defined(PN_LLAMA_EMBD_RED) && PN_LLAMA_EMBD_RED == 1   /* red: the next token's row */
    token = (token + 1) % (uint32_t)g->output.rows;
#endif
    return llama_gpu_weight_row_f32(&g->output, (int)token, g->h_embd_raw, out);
}

/* Whether the embedding lookups read token_embd's GGUF bytes (llama.c's rows: no table, not the die). */
static bool rows_read_gguf(const pn_llama_qweights *qw)
{
    return !qw->tok_embd && qw->embd_row && qw->embd_row_ctx == qw;
}

/* A tied head on the die in its stored values (F32, F16, BF16) holds every embedding row exactly: the
 * lookups read a row there (n_embd values a token), and the host keeps neither an f32 table nor
 * token_embd's bytes. 1 when it switched. PN_LLAMA_EMBD_HOST=1 (the comparison arm) keeps the host's. */
static int embd_rows_to_die(pn_model *model, pn_llama_gpu *g)
{
    pn_llama_qweights *qw = (pn_llama_qweights *)model->weights;
    const pn_gguf_tensor_info *embd = pn_gguf_find_tensor(qw->gguf, "token_embd.weight");
    const char *host = getenv("PN_LLAMA_EMBD_HOST");
    if ((host && host[0] == '1') || (!qw->tok_embd && !rows_read_gguf(qw)) || !embd ||
        qw->output.data != (const char *)qw->gguf->data + embd->offset || !llama_gpu_weight_row_exact(&g->output) ||
        g->output.rows != qw->n_vocab || g->output.cols != qw->n_embd)
        return 0;
    const size_t table = qw->tok_embd ? (size_t)qw->n_vocab * (size_t)qw->n_embd * sizeof(float) : 0;
    qw->embd_row = gpu_embd_row;
    qw->embd_row_ctx = g;
    free(qw->tok_embd);
    qw->tok_embd = NULL;
    fprintf(stderr, "llama: embedding rows read from the head on the die (host table freed: %zu MiB)\n", table >> 20);
    return 1;
}

/* Token's embedding row on the host: tok_embd's, or one read on the die into g->h_embd. */
static const float *embd_of(const pn_llama_qweights *qw, pn_llama_gpu *g, uint32_t token)
{
    if (qw->tok_embd)
        return qw->tok_embd + (size_t)token * g->n_embd;
    pn_llama_embd_row(qw, token, g->h_embd);
    return g->h_embd;
}

const float *llama_cuda_embd_of(pn_model *model, pn_llama_gpu *g, uint32_t token)
{
    return embd_of((const pn_llama_qweights *)model->weights, g, token);
}

/* A coded GGUF (.ingot) uploads layer by layer: decode a layer's tensors, upload them,
 * give the decoded bytes back, so the host holds one layer. A plain GGUF: no-ops. */
static bool pick_layer(const char *name, void *ctx)
{
    char p[24];
    int n = snprintf(p, sizeof p, "blk.%d.", *(const int *)ctx);
    return strncmp(name, p, (size_t)n) == 0;
}

static bool pick_head(const char *name, void *ctx)
{
    (void)ctx;
    return strcmp(name, "output.weight") == 0 || strcmp(name, "token_embd.weight") == 0;
}

static bool pick_embd(const char *name, void *ctx)
{
    (void)ctx;
    return strcmp(name, "token_embd.weight") == 0;
}

/* The head's tensors to give back after its upload: token_embd stays while the lookups read it. */
static bool pick_head_done(const char *name, void *ctx)
{
    return strcmp(name, "output.weight") == 0 ||
           (strcmp(name, "token_embd.weight") == 0 && !rows_read_gguf((const pn_llama_qweights *)ctx));
}

int pn_llama_gpu_upload(pn_model *model)
{
    return pn_llama_gpu_upload_fmt(model, llama_gpu_format_from_env());
}

/* The upload; rows_only: the layers only (no head; hidden rows), on `borrow` (another part's context on the same
 * die, not freed here) when it is given. */
static int gpu_upload(pn_model *model, pn_llama_gpu_format fmt, int rows_only, fc_cuda_ctx *borrow);

int pn_llama_gpu_upload_fmt(pn_model *model, pn_llama_gpu_format fmt)
{
    return gpu_upload(model, fmt, 0, NULL);
}

int pn_llama_gpu_upload_rows(pn_model *model, pn_llama_gpu_format fmt, void *ctx)
{
    return gpu_upload(model, fmt, 1, ctx);
}

int pn_llama_gpu_upload_on(pn_model *model, pn_llama_gpu_format fmt, void *ctx)
{
    return ctx ? gpu_upload(model, fmt, 0, ctx) : -1;
}

static int gpu_upload(pn_model *model, pn_llama_gpu_format fmt, int rows_only, fc_cuda_ctx *borrow)
{
    if (!model || !model->weights)
        return -1;
    pn_llama_qweights *qw = (pn_llama_qweights *)model->weights;
    if (!qw->is_quantized)
        return -1;                     /* F32 legacy path stays on the CPU */
    pn_config *cfg = &model->config;
    if (cfg->n_experts > 0) {
        pn_accel_refusal_note("this build has no GPU forward for a MoE llama-family model");
        return -1;
    }
    if (!borrow && !fc_available())
        return 0;                      /* graceful skip (no GPU); a borrowed context is its die */
    if (model->gpu)
        return 0;                      /* idempotent */

    pn_llama_gpu *g = calloc(1, sizeof(*g));
    if (!g)
        return -1;
    /* Honour the explicit placement (`--dies N`). Hard-coding ordinal 0 here
     * only worked when CUDA_VISIBLE_DEVICES happened to pin the die to 0; with
     * the full device list visible it put a model asked for die 6 onto die 0 —
     * a die another serve owns. Unplaced models keep the ordinal-0 default. */
    int die = (model->n_gpu_dies > 0) ? model->gpu_dies[0] : 0;
    g->ctx = borrow ? borrow : fc_cuda_init_device(die);
    g->ctx_borrowed = borrow != NULL;
    g->rows_only = rows_only;
    if (!g->ctx || !fc_cuda_ctx_available(g->ctx)) {
        fprintf(stderr, "llama: fc_cuda_init_device(%d) failed\n", die);
        pn_accel_refusal_note("no CUDA context on GPU die %d", die);
        free(g);
        return -1;
    }
    fprintf(stderr, "llama: GPU upload -> die %d\n", die);
    g->n_layers = qw->n_layers;
    g->n_embd = cfg->n_embd;
    g->n_vocab = cfg->n_vocab;
    g->layers = calloc(qw->n_layers, sizeof(*g->layers));
    if (!g->layers)
        goto fail;

    int head_dim = pn_head_dim(cfg);
    int q_rows = cfg->n_head * head_dim;
    int kv_rows = cfg->n_kv_head * head_dim;

    for (int i = 0; i < qw->n_layers; i++) {
        pn_llama_qlayer *l = &qw->layers[i];
        llama_gpu_layer *d = &g->layers[i];
        if (pn_gguf_acquire(qw->gguf, pick_layer, &i, 0) != 0)
            goto fail;
        d->attn_norm = llama_gpu_vec_upload(g->ctx, l->attn_norm, cfg->n_embd);
        d->ffn_norm  = llama_gpu_vec_upload(g->ctx, l->ffn_norm, cfg->n_embd);
        if (llama_gpu_weight_upload(g->ctx, &d->wq, &l->wq, fmt) != 0 ||
            llama_gpu_weight_upload(g->ctx, &d->wk, &l->wk, fmt) != 0 ||
            llama_gpu_weight_upload(g->ctx, &d->wv, &l->wv, fmt) != 0 ||
            llama_gpu_weight_upload(g->ctx, &d->wo, &l->wo, fmt) != 0 ||
            llama_gpu_weight_upload(g->ctx, &d->w_gate, &l->w_gate, fmt) != 0 ||
            llama_gpu_weight_upload(g->ctx, &d->w_up, &l->w_up, fmt) != 0 ||
            llama_gpu_weight_upload(g->ctx, &d->w_down, &l->w_down, fmt) != 0)
            goto fail;
        if (!d->attn_norm || !d->ffn_norm ||
            !layer_weight_ok(&d->wq) || !layer_weight_ok(&d->wk) ||
            !layer_weight_ok(&d->wv) || !layer_weight_ok(&d->wo) ||
            !layer_weight_ok(&d->w_gate) || !layer_weight_ok(&d->w_up) ||
            !layer_weight_ok(&d->w_down)) {
            fprintf(stderr, "llama: layer %d has a weight the GPU can't hold; "
                            "aborting GPU upload\n", i);
            goto fail;
        }
#if !(defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 3)   /* red: layers stay decoded */
        pn_gguf_release(qw->gguf, pick_layer, &i);   /* every weight is on the die */
#endif
    }

    /* The head: token_embd's bytes are only the head's when tied (the lookup reads the f32 copy, or its
     * rows from these bytes, which then stay), so an untied head's file gives them back before decoding
     * output.weight. A rows-only upload has no head: the lookups read token_embd on the host. */
    pn_gguf_tensor_info *embd = pn_gguf_find_tensor(qw->gguf, "token_embd.weight");
    if (!rows_only && embd && qw->output.data != (const char *)qw->gguf->data + embd->offset && !rows_read_gguf(qw))
        pn_gguf_release(qw->gguf, pick_embd, NULL);
    if (!rows_only && pn_gguf_acquire(qw->gguf, pick_head, NULL, 0) != 0)
        goto fail;
    if (!rows_only) {
        g->output_norm = llama_gpu_vec_upload(g->ctx, qw->output_norm, cfg->n_embd);
        if (llama_gpu_weight_upload(g->ctx, &g->output, &qw->output, fmt) != 0)
            goto fail;
        if (!g->output_norm || !layer_weight_ok(&g->output)) {
            fprintf(stderr, "llama: LM head not GPU-resident; aborting GPU upload\n");
            goto fail;
        }
        pn_gguf_release(qw->gguf, pick_head_done, qw);
    }

    /* Persistent per-token scratch. */
    g->q_rows = q_rows;
    g->k_rows = kv_rows;
    g->v_rows = kv_rows;
    g->d_hidden    = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_embd * sizeof(float));
    g->d_normed    = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_embd * sizeof(float));
    g->d_q         = fc_buffer_alloc_ctx(g->ctx, (size_t)q_rows * sizeof(float));
    g->d_k         = fc_buffer_alloc_ctx(g->ctx, (size_t)kv_rows * sizeof(float));
    g->d_v         = fc_buffer_alloc_ctx(g->ctx, (size_t)kv_rows * sizeof(float));
    g->d_attn      = fc_buffer_alloc_ctx(g->ctx, (size_t)q_rows * sizeof(float));
    g->d_attn_proj = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_embd * sizeof(float));
    g->d_gate      = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_ff * sizeof(float));
    g->d_up        = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_ff * sizeof(float));
    g->d_ffn_out   = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_embd * sizeof(float));
    g->d_logits    = fc_buffer_alloc_ctx(g->ctx, (size_t)cfg->n_vocab * sizeof(float));
    g->h_q    = malloc((size_t)q_rows * sizeof(float));
    g->h_k    = malloc((size_t)kv_rows * sizeof(float));
    g->h_v    = malloc((size_t)kv_rows * sizeof(float));
    g->h_attn = malloc((size_t)q_rows * sizeof(float));
    g->h_embd = malloc((size_t)cfg->n_embd * sizeof(float));
    g->h_embd_raw = malloc((size_t)cfg->n_embd * sizeof(uint16_t));
    if (!g->d_hidden || !g->d_normed || !g->d_q || !g->d_k || !g->d_v ||
        !g->d_attn || !g->d_attn_proj || !g->d_gate || !g->d_up ||
        !g->d_ffn_out || !g->d_logits || !g->h_q || !g->h_k || !g->h_v ||
        !g->h_attn || !g->h_embd || !g->h_embd_raw)
        goto fail;

    g->format = fmt;
    g->head_dim = head_dim;
    g->n_head = cfg->n_head;
    g->n_kv_head = cfg->n_kv_head;
    g->n_ff = cfg->n_ff;
    if (llama_cuda_on_die_eligible(model, g) && llama_cuda_on_die_setup(model, g) != 0)
        goto fail;
    if (rows_only && !g->on_die) {
        fprintf(stderr, "llama: a rows-only upload needs attention on the die\n");
        goto fail;
    }

    g->loaded = 1;
    model->gpu = g;
    if (rows_only) {   /* each layer's pages went back after its upload; token_embd stays for the lookups */
        fprintf(stderr, "llama: on GPU (single die, %d layers, rows only, no head)\n", g->n_layers);
        return 0;
    }
    if (embd_rows_to_die(model, g)) {
#if !(defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 11)   /* red: token_embd's bytes stay */
        pn_gguf_release(qw->gguf, pick_embd, NULL);   /* the die gives the rows: token_embd's bytes go */
#endif
    }
    /* Weights are fully device-resident now — drop the host mmap page cache
     * (gated on QWEN35_DROP_WEIGHTS until validated on a K80 host). */
    llama_gpu_drop_weight_pages(model);
    fprintf(stderr, "llama: on GPU (single die, %d layers, attention %s%s)\n", g->n_layers,
            g->on_die ? "on die" : "on host", g->on_die && !g->graph_on ? ", no decode graph" : "");
    return 0;

fail:
    pn_accel_refusal_note("the upload to GPU die %d failed (an allocation; see the log "
                          "above)", die);
    model->gpu = g;          /* let pn_llama_gpu_free reclaim partial state */
    pn_llama_gpu_free(model);
    return -1;
}

/* Rows of g that differ from w's host rows, bit for bit (or -1 when either side is not exact dense rows). */
static long verify_weight(const llama_gpu_weight *g, const pn_qweight *w, float *dev, float *host, unsigned char *raw)
{
    if (!llama_gpu_weight_row_exact(g) || !w || w->rows != g->rows || w->cols != g->cols)
        return -1;
    long bad = 0;
    for (int r = 0; r < g->rows; r++) {
        if (llama_gpu_weight_row_f32(g, r, raw, dev) != 0 || llama_gpu_host_row_f32(w, r, host) != 0)
            return -1;
        bad += memcmp(dev, host, (size_t)g->cols * sizeof(float)) != 0;
    }
    return bad;
}

long pn_llama_cuda_verify_weights(pn_model *model)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    pn_llama_qweights *qw = model ? (pn_llama_qweights *)model->weights : NULL;
    if (!g || !g->loaded || !qw || g->rows_only)
        return -1;
    int cols = g->n_embd > g->n_ff ? g->n_embd : g->n_ff;
    if (g->q_rows > cols)
        cols = g->q_rows;
    float *dev = malloc((size_t)cols * sizeof(float)), *host = malloc((size_t)cols * sizeof(float));
    unsigned char *raw = malloc((size_t)cols * sizeof(uint16_t));
    long bad = dev && host && raw ? 0 : -1;
    for (int i = 0; bad >= 0 && i < g->n_layers; i++) {
        const llama_gpu_layer *d = &g->layers[i];
        const pn_llama_qlayer *l = &qw->layers[i];
        const llama_gpu_weight *gw[] = { &d->wq, &d->wk, &d->wv, &d->wo, &d->w_gate, &d->w_up, &d->w_down };
        const pn_qweight *hw[] = { &l->wq, &l->wk, &l->wv, &l->wo, &l->w_gate, &l->w_up, &l->w_down };
        if (pn_gguf_acquire(qw->gguf, pick_layer, &i, 0) != 0) {
            bad = -1;
            break;
        }
        for (int j = 0; bad >= 0 && j < 7; j++) {
            long b = verify_weight(gw[j], hw[j], dev, host, raw);
            bad = b < 0 ? -1 : bad + b;
        }
        pn_gguf_release(qw->gguf, pick_layer, &i);
    }
    if (bad >= 0 && pn_gguf_acquire(qw->gguf, pick_head, NULL, 0) == 0) {
        long b = verify_weight(&g->output, &qw->output, dev, host, raw);
        bad = b < 0 ? -1 : bad + b;
        pn_gguf_release(qw->gguf, pick_head_done, qw);
    } else {
        bad = -1;
    }
    free(dev);
    free(host);
    free(raw);
    return bad;
}

int pn_llama_model_gpu_loaded(const pn_model *model)
{
    if (!model || !model->gpu)
        return 0;
    return ((const pn_llama_gpu *)model->gpu)->loaded;
}

void *pn_llama_cuda_ctx(const pn_model *model)
{
    return pn_llama_model_gpu_loaded(model) ? ((const pn_llama_gpu *)model->gpu)->ctx : NULL;
}

int pn_llama_cuda_kv_sets(pn_model *model, int n)
{
    if (!model || !model->gpu)
        return -1;
    pn_llama_gpu *g = (pn_llama_gpu *)model->gpu;
    return g->on_die ? llama_cuda_kv_sets(g, n) : 0;   /* the host arm reads each state's ring */
}

int pn_llama_cuda_decode_kps(pn_model *model, int kps)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    if (!g || !g->on_die || kps < 16 || kps % 16)
        return -1;
    if (g->kps != kps) {
        g->kps = kps;
        llama_cuda_graphs_drop(g);   /* their launches carry the old plan */
    }
    return 0;
}

int pn_llama_cuda_head_rows(pn_model *model, int row0, int n)
{
    pn_llama_gpu *g = model ? (pn_llama_gpu *)model->gpu : NULL;
    if (!g || !g->output.bytes || n < 0 || row0 < 0 || (n > 0 && row0 + n > g->output.rows))
        return -1;
    if (g->head_n == n && (n == 0 || g->head_row0 == row0))
        return 0;
    if (g->head_sub.bytes)
        fc_buffer_free_view(g->head_sub.bytes);
    memset(&g->head_sub, 0, sizeof(g->head_sub));
    g->head_row0 = g->head_n = 0;
    if (n > 0) {
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 12   /* red: the rows one late */
        row0 += row0 + n < g->output.rows;
#endif
        llama_gpu_weight sub = g->output;
        sub.bytes = fc_buffer_offset_view(g->output.bytes, (size_t)row0 * (size_t)g->output.row_stride);
        sub.rows = n;
        if (!sub.bytes)
            return -1;
        g->head_sub = sub;
        g->head_row0 = row0;
        g->head_n = n;
    }
    llama_cuda_graphs_drop(g);   /* their head launch names the old rows */
    return 0;
}

int pn_llama_cuda_kv_drop(pn_model *model)
{
    if (!model || !model->gpu)
        return -1;
    pn_llama_gpu *g = (pn_llama_gpu *)model->gpu;
    return g->on_die ? llama_cuda_kv_drop(g) : 0;
}

int pn_llama_cuda_attention_on_die(const pn_model *model)
{
    return pn_llama_model_gpu_loaded(model) && ((const pn_llama_gpu *)model->gpu)->on_die;
}

void pn_llama_gpu_free(pn_model *model)
{
    if (!model || !model->gpu)
        return;
    pn_llama_gpu *g = (pn_llama_gpu *)model->gpu;
    pn_llama_qweights *qw = (pn_llama_qweights *)model->weights;
    if (qw && qw->embd_row_ctx == g) {   /* only freed with the model: its rows go with the die */
        qw->embd_row = NULL;
        qw->embd_row_ctx = NULL;
    }
    llama_cuda_kv_release(model, g);   /* the bound sequence's KV back to its host tensors */
    if (g->head_sub.bytes)
        fc_buffer_free_view(g->head_sub.bytes);
    g->head_sub.bytes = NULL;
    llama_cuda_on_die_free(g);
    if (g->layers) {
        for (int i = 0; i < g->n_layers; i++) {
            llama_gpu_layer *d = &g->layers[i];
            fc_buffer_free(d->attn_norm);
            fc_buffer_free(d->ffn_norm);
            fc_buffer_free(d->bq);
            fc_buffer_free(d->bk);
            fc_buffer_free(d->bv);
            fc_buffer_free(d->wq.bytes);
            fc_buffer_free(d->wk.bytes);
            fc_buffer_free(d->wv.bytes);
            fc_buffer_free(d->wo.bytes);
            fc_buffer_free(d->w_gate.bytes);
            fc_buffer_free(d->w_up.bytes);
            fc_buffer_free(d->w_down.bytes);
        }
        free(g->layers);
    }
    fc_buffer_free(g->output_norm);
    fc_buffer_free(g->output.bytes);
    fc_buffer_free(g->d_hidden);
    fc_buffer_free(g->d_normed);
    fc_buffer_free(g->d_q);
    fc_buffer_free(g->d_k);
    fc_buffer_free(g->d_v);
    fc_buffer_free(g->d_attn);
    fc_buffer_free(g->d_attn_proj);
    fc_buffer_free(g->d_gate);
    fc_buffer_free(g->d_up);
    fc_buffer_free(g->d_ffn_out);
    fc_buffer_free(g->d_logits);
    free(g->h_q);
    free(g->h_k);
    free(g->h_v);
    free(g->h_attn);
    free(g->h_embd);
    free(g->h_embd_raw);
    if (g->ctx && !g->ctx_borrowed)
        fc_cuda_ctx_free(g->ctx);
    free(g);
    model->gpu = NULL;
}

/* ============================================================
 * Host RoPE + GQA-softmax attention (bit-parity with the CPU oracle)
 * ============================================================ */

/* Interleaved RoPE (the permuted Llama-family GGUF layout) — identical math to
 * llama.c apply_rope_raw. MiniCPM5 (PN_ARCH_LLAMA) takes this path. */
static void llama_rope_raw(float *data, int n_heads, int head_dim,
                           int rope_dim, int pos, float theta_base)
{
    int rot = (rope_dim > 0 && rope_dim <= head_dim) ? rope_dim : head_dim;
    for (int h = 0; h < n_heads; h++) {
        float *head = data + h * head_dim;
        for (int i = 0; i < rot; i += 2) {
            float freq = 1.0f / powf(theta_base, (float)i / (float)rot);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle), sin_a = sinf(angle);
            float x0 = head[i], x1 = head[i + 1];
            head[i]     = x0 * cos_a - x1 * sin_a;
            head[i + 1] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/* NEOX RoPE (the unpermuted Qwen2/Qwen3 GGUF layout) — identical to llama.c
 * apply_rope_neox. */
static void llama_rope_neox(float *data, int n_heads, int head_dim,
                            int rope_dim, int pos, float theta_base)
{
    int rot = (rope_dim > 0 && rope_dim <= head_dim) ? rope_dim : head_dim;
    int half = rot / 2;
    for (int h = 0; h < n_heads; h++) {
        float *head = data + h * head_dim;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(theta_base, (float)(2 * i) / (float)rot);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle), sin_a = sinf(angle);
            float x0 = head[i], x1 = head[i + half];
            head[i]        = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/* GQA softmax attention for all heads — identical math to llama.c
 * compute_attn_heads (full-precision softmax, weighted V sum). Serial: attention
 * is tiny relative to the projections and this runs on 2 host cores. */
static void llama_attn_heads(const float *q, const float *k_cache,
                             const float *v_cache, float *attn_out,
                             float *scores, int n_head, int n_kv_groups,
                             int head_dim, int max_seq, int seq_len, float scale)
{
    for (int qh = 0; qh < n_head; qh++) {
        int kv_h = qh / n_kv_groups;
        const float *q_vec = q + (size_t)qh * head_dim;
        const float *k_base = k_cache + (size_t)kv_h * max_seq * head_dim;
        const float *v_base = v_cache + (size_t)kv_h * max_seq * head_dim;
        float *out_vec = attn_out + (size_t)qh * head_dim;
        for (int s = 0; s < seq_len; s++)
            scores[s] = pn_dot_f32(q_vec, k_base + (size_t)s * head_dim, head_dim) * scale;
        float max_score = scores[0];
        for (int s = 1; s < seq_len; s++)
            if (scores[s] > max_score) max_score = scores[s];
        float sum_exp = 0.0f;
        for (int s = 0; s < seq_len; s++) {
            scores[s] = expf(scores[s] - max_score);
            sum_exp += scores[s];
        }
        float inv_sum = 1.0f / sum_exp;
        memset(out_vec, 0, head_dim * sizeof(float));
        for (int s = 0; s < seq_len; s++) {
            float w_s = scores[s] * inv_sum;
            const float *v_vec = v_base + (size_t)s * head_dim;
            for (int d = 0; d < head_dim; d++)
                out_vec[d] += w_s * v_vec[d];
        }
    }
}

/* ============================================================
 * Forward
 * ============================================================ */

tm_tensor *llama_cuda_logits_out(pn_llama_gpu *g)
{
    const int n = g->head_n > 0 ? g->head_n : g->n_vocab;   /* the head's rows (pn_llama_cuda_head_rows) */
    float *logits_raw = malloc((size_t)n * sizeof(float));
    if (!logits_raw)
        return NULL;
    fc_sync_ctx(g->ctx);
    fc_buffer_to_cpu_at(g->d_logits, logits_raw, 0, (size_t)n * sizeof(float));
    int64_t logits_shape[] = { n };
    tm_tensor *logits_t = tm_from_data(logits_raw, logits_shape, 1, TM_F32);
    tm_tensor *logits = logits_t ? tm_clone(logits_t) : NULL;
    if (logits_t) tm_free(logits_t);
    free(logits_raw);
    return logits;
}

/* The final-normed row (d_normed, after the output norm) into state->hidden_out when the caller asked for
 * it; call after llama_cuda_logits_out (which syncs). One D2H of n_embd floats, only when set. */
void llama_cuda_hidden_out(pn_llama_gpu *g, const pn_state *state)
{
#if defined(PN_LLAMA_CUDA_RED) && PN_LLAMA_CUDA_RED == 5   /* red: the row before the output norm */
    fc_buffer *row = g->d_hidden;
#else
    fc_buffer *row = g->d_normed;
#endif
    if (state && state->hidden_out)
        fc_buffer_to_cpu_n(row, state->hidden_out, (size_t)g->n_embd * sizeof(float));
}

/* One token with attention on the die; NULL when this state must take the host arm
 * (positions past the cache ring, or a device KV that cannot be bound). */
static tm_tensor *forward_on_die(pn_model *model, pn_llama_gpu *g, uint32_t token,
                                 pn_state *state)
{
    pn_llama_qweights *qw = (pn_llama_qweights *)model->weights;
    pn_llama_kv_cache *kv = (pn_llama_kv_cache *)state->kv_cache;
    int pos = state->pos;
    if (!kv || pos + 1 > kv->max_seq || llama_cuda_kv_bind(model, g, state, pos + 1) != 0) {
        llama_cuda_kv_release(model, g);
        return NULL;
    }
    const float *row = state->embd_override ? state->embd_override : embd_of(qw, g, token);
    fc_buffer_from_cpu(g->d_hidden, row);
    int32_t pos32 = pos;
    fc_buffer_from_cpu_n(g->d_pos, &pos32, sizeof pos32);
    llama_cuda_decode_step_graph(model, g, pos);
    tm_tensor *logits = llama_cuda_logits_out(g);
    if (logits) {
        llama_cuda_hidden_out(g, state);
        g->kv_valid = pos + 1;
        state->pos++;
    }
    return logits;
}

tm_tensor *pn_llama_forward_cuda(pn_model *model, uint32_t token, pn_state *state)
{
    if (!model || !state || !model->weights || !model->gpu)
        return NULL;
    pn_llama_gpu *g = (pn_llama_gpu *)model->gpu;
    if (!g->loaded || g->rows_only)   /* rows only: no head, no logits */
        return NULL;
    if (g->on_die) {
        tm_tensor *logits = forward_on_die(model, g, token, state);
        if (logits)
            return logits;
    }
    if (g->kv_bound == state->kv_cache)   /* the host arm owns this sequence now */
        llama_cuda_kv_release(model, g);
    pn_llama_qweights *qw = (pn_llama_qweights *)model->weights;
    pn_llama_kv_cache *kv = (pn_llama_kv_cache *)state->kv_cache;
    pn_config *cfg = &model->config;
    fc_cuda_ctx *ctx = g->ctx;

    int n_embd = cfg->n_embd;
    int head_dim = pn_head_dim(cfg);
    int n_kv_groups = cfg->n_head / cfg->n_kv_head;
    int max_seq = kv->max_seq;
    int pos = state->pos;
    float eps = cfg->rms_norm_eps;

    /* 1. Token embedding -> device hidden. */
    if (state->embd_override)
        fc_buffer_from_cpu(g->d_hidden, state->embd_override);
    else
        fc_buffer_from_cpu(g->d_hidden, embd_of(qw, g, token));

    float *scores = malloc((size_t)max_seq * sizeof(float));
    if (!scores)
        return NULL;

    for (int layer = 0; layer < cfg->n_layer; layer++) {
        llama_gpu_layer *d = &g->layers[layer];

        /* === Attention === */
        fc_rms_norm_ctx(ctx, g->d_hidden, d->attn_norm, g->d_normed, n_embd, eps);
        llama_gpu_matvec(ctx, &d->wq, g->d_normed, g->d_q, g->h_q, g->h_q);
        llama_gpu_matvec(ctx, &d->wk, g->d_normed, g->d_k, g->h_k, g->h_k);
        llama_gpu_matvec(ctx, &d->wv, g->d_normed, g->d_v, g->h_v, g->h_v);

        /* RoPE + GQA softmax on the host (parity with the CPU oracle). */
        fc_sync_ctx(ctx);
        fc_buffer_to_cpu(g->d_q, g->h_q);
        fc_buffer_to_cpu(g->d_k, g->h_k);
        fc_buffer_to_cpu(g->d_v, g->h_v);

        /* Biases (Qwen2) + per-head Q/K RMSNorm (Qwen3), the CPU oracle's own code.
         * Skipping it ran Qwen3 attention on un-normed q/k: garbage text. */
        pn_llama_qkv_finish(&qw->layers[layer], cfg, g->h_q, g->h_k, g->h_v);

        if (pn_arch_rope_type(cfg->arch) == PN_ROPE_NEOX) {   /* llama.cpp's pairing for the arch */
            llama_rope_neox(g->h_q, cfg->n_head, head_dim, cfg->rope_dim, pos, cfg->rope_theta);
            llama_rope_neox(g->h_k, cfg->n_kv_head, head_dim, cfg->rope_dim, pos, cfg->rope_theta);
        } else {
            llama_rope_raw(g->h_q, cfg->n_head, head_dim, cfg->rope_dim, pos, cfg->rope_theta);
            llama_rope_raw(g->h_k, cfg->n_kv_head, head_dim, cfg->rope_dim, pos, cfg->rope_theta);
        }

        float *k_cache_data = (float *)kv->k_cache[layer]->data;
        float *v_cache_data = (float *)kv->v_cache[layer]->data;
        int cache_pos = pos % max_seq;
        for (int h = 0; h < cfg->n_kv_head; h++) {
            memcpy(k_cache_data + ((size_t)h * max_seq + cache_pos) * head_dim,
                   g->h_k + (size_t)h * head_dim, head_dim * sizeof(float));
            memcpy(v_cache_data + ((size_t)h * max_seq + cache_pos) * head_dim,
                   g->h_v + (size_t)h * head_dim, head_dim * sizeof(float));
        }

        int seq_len = (pos + 1 < max_seq) ? pos + 1 : max_seq;
        llama_attn_heads(g->h_q, k_cache_data, v_cache_data, g->h_attn, scores,
                         cfg->n_head, n_kv_groups, head_dim, max_seq, seq_len,
                         1.0f / sqrtf((float)head_dim));

        /* Output projection + residual, back on the GPU. */
        fc_buffer_from_cpu(g->d_attn, g->h_attn);
        llama_gpu_matvec(ctx, &d->wo, g->d_attn, g->d_attn_proj,
                         g->h_attn, g->h_attn);
        fc_add_ctx(ctx, g->d_hidden, g->d_attn_proj, g->d_hidden, n_embd);

        /* === SwiGLU FFN === */
        fc_rms_norm_ctx(ctx, g->d_hidden, d->ffn_norm, g->d_normed, n_embd, eps);
        llama_gpu_matvec(ctx, &d->w_gate, g->d_normed, g->d_gate, g->h_q, g->h_q);
        llama_gpu_matvec(ctx, &d->w_up, g->d_normed, g->d_up, g->h_q, g->h_q);
        fc_moe_silu_mul_ctx(ctx, g->d_gate, g->d_up, g->d_gate, cfg->n_ff);
        llama_gpu_matvec(ctx, &d->w_down, g->d_gate, g->d_ffn_out, g->h_q, g->h_q);
        fc_add_ctx(ctx, g->d_hidden, g->d_ffn_out, g->d_hidden, n_embd);
    }

    /* Final norm + LM head. */
    fc_rms_norm_ctx(ctx, g->d_hidden, g->output_norm, g->d_normed, n_embd, eps);
    llama_gpu_matvec(ctx, llama_cuda_head(g), g->d_normed, g->d_logits, g->h_q, g->h_q);

    free(scores);
    tm_tensor *logits = llama_cuda_logits_out(g);
    if (logits)
        llama_cuda_hidden_out(g, state);

    state->pos++;
    return logits;
}

#endif /* USE_CUDA */
