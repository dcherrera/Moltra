/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini on p150: a teacher-forced forward over a prompt that
 * writes tools/oracle/qwen36_oracle_compare's three files, so the card and the CPU oracle compare position by
 * position:
 *   OUT.pos.bin     one record a position: position, input token, target (the next prompt token, -1 at the end),
 *                   argmax, logsumexp, the target's logit, the top-16 ids and logits;
 *   OUT.logits.f32  the whole vocabulary a position (vocab floats);
 *   OUT.routing.bin one record a visit (48 a token): the k expert ids (int32, rank order), the k selection keys and
 *                   the best unchosen key (fp32; 0 on the card, which does not report them).
 *
 *   inkling2_fwd_dump MODEL.gguf TOKENS OUT POSITIONS [--threads N] [--bf16-moe] [--bf16-dense] [--bf16-attn MASK]
 *                     [--sum-order N] [--probe-attn FLAGS] [--mix-card] [--shadow FILE] [--replay] [--card] [--dense] [--topn N] [--attn] [--proj] [--pre] [--stream N]
 *
 * MODEL: the metadata GGUF with PN_FTTW_ORACLE=<release .fttw>. TOKENS: ids or a ".txt" prompt
 * (inkling2_tokens.h). --bf16-moe: the CPU forward rounds the MoE operands as the card does (the bf16-operand
 * floor). --bf16-dense: the dense matmuls' inputs and outputs too (the stage-B floor). --bf16-attn MASK: the attention
 * as the card's flash decode, rounded to bf16 at the PN_IK_ATTN_BF16_* points in MASK (127 all; 128 the flash form unrounded; inkling2.h).
 * --sum-order N (0..7, with MASK 128 and no rounding bit): which fp32 association of that flash form (inkling2_sumorder.h). A rounding bit ignores it.
 * --probe-attn FLAGS (CPU only): every head's attention as inkling2_attnprobe.h's card model under FLAGS
 * (PN_IK_PROBE_*; 79 the card's points, 30831 the hi / lo fix); wins over --bf16-attn.
 * --mix-card (CPU only): every depth mix (and the FFN / head norm after one) in the card stream's arithmetic
 * (foundry tt/tests/ft_tt_ikres_model.h): the card stream's emulation.
 * --shadow FILE (CPU only): at every visit, each inkling2_attnprobe.h variant's attention carried to that visit's
 * router, one record a visit to FILE; the trajectory and the three files are unchanged by it.
 * --replay with --shadow (USE_TT builds): the card open for the shadow's kind-7 variants only (pn_ik_tt_replay: the
 * FFN mix and the router replayed there on the shadow's own states); the forward stays the CPU's.
 * --card: the MoE of every
 * visit runs on the p150 (inkling2_tt.h; USE_TT builds), over the same FTTW; --dense with it: the dense matmuls
 * too (PN_IK_TT_DENSE); --topn N with both: the head on the card too (PN_IK_TT_HEAD), only its top N crossing (the
 * logits rows are -inf outside them, so their fnv64 is the top-N arm's own); --attn with both: every visit's
 * attention, gate and output projection on the card too (pn_ik_tt_attention); --proj with --attn: the loop
 * controllers, attention norms and projections too (pn_ik_tt_projections); --pre with --proj: the convs, clips,
 * norms, K / V cache and history too (ikattn_pre), the whole attention side of every visit; --stream 1 with --pre:
 * the residual stream there too (pn_ik_tt_stream: the MoE's output conv on the host), --stream 2 its
 * conv as well.
 * Prints tokens/s, the logits fnv64 and the argmax fnv64 (two runs over the same tokens must print the same; a
 * top-N arm's argmax fnv64 equals the whole-row arm's when its greedy tokens do).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "inkling2_tokens.h"
#include "../src/models/inkling2_sumorder.h"
#ifdef USE_TT
#include "../src/models/inkling2_tt.h"
#endif
#ifdef USE_THREADS
#include "threadpool/threadpool.h"
#endif

#define TOP 16
#define MAX_K 16

typedef struct {
    int32_t position, input_token, target_token, argmax;
    float logsumexp, target_logit;
    int32_t top_ids[TOP];
    float top_logits[TOP];
} pos_record;

typedef struct {
    FILE *f;
    int k, bad;
    int32_t ids[MAX_K];
    float keys[MAX_K + 1];
    int have_ids;
} route_sink;

/* "ffn_route" then, on the CPU, "ffn_route_key": one record a visit, written at the next visit or the end. */
static void flush_route(route_sink *r) {
    if (!r->have_ids)
        return;
    r->bad |= fwrite(r->ids, sizeof(int32_t), (size_t)r->k, r->f) != (size_t)r->k;
    r->bad |= fwrite(r->keys, sizeof(float), (size_t)r->k + 1, r->f) != (size_t)r->k + 1;
    r->have_ids = 0;
}

static void on_trace(const char *name, int slot, const float *v, int n, void *user) {
    route_sink *r = user;

    (void)slot;
    if (strcmp(name, "ffn_route") == 0) {
        flush_route(r);
        if (n != r->k) {
            r->bad = 1;
            return;
        }
        for (int i = 0; i < n; i++)
            r->ids[i] = (int32_t)v[i];
        memset(r->keys, 0, sizeof(r->keys));
        r->have_ids = 1;
    } else if (strcmp(name, "ffn_route_key") == 0) {
        if (!r->have_ids || n != r->k + 1)
            r->bad = 1;
        else
            memcpy(r->keys, v, (size_t)n * sizeof(float));
    }
}

static void fill_record(const float *logits, int vocab, pos_record *rec) {
    double m = -INFINITY, s = 0.0;
    float floor_logit;

    for (int i = 0; i < TOP; i++)
        rec->top_ids[i] = -1, rec->top_logits[i] = -INFINITY;
    for (int v = 0; v < vocab; v++) {
        if (logits[v] > m)
            m = logits[v];
        if (logits[v] > rec->top_logits[TOP - 1]) { /* insertion into the descending top list, lowest id on a tie */
            int at = TOP - 1;
            while (at > 0 && logits[v] > rec->top_logits[at - 1]) {
                rec->top_logits[at] = rec->top_logits[at - 1];
                rec->top_ids[at] = rec->top_ids[at - 1];
                at--;
            }
            rec->top_logits[at] = logits[v];
            rec->top_ids[at] = v;
        }
    }
    for (int v = 0; v < vocab; v++)
        s += exp((double)logits[v] - m);
    floor_logit = rec->target_token >= 0 && rec->target_token < vocab ? logits[rec->target_token] : 0.0f;
    rec->argmax = rec->top_ids[0];
    rec->logsumexp = (float)(m + log(s));
    rec->target_logit = floor_logit;
}

int main(int argc, char **argv) {
    pn_ik_model *m;
    pn_ik_state *s;
    route_sink route = {0};
    FILE *shadow = NULL;
    int n = 0, *tokens, positions, card = 0, replay = 0, dense = 0, topn = 0, attn = 0, proj = 0, pre = 0, stream = 0, threads = 1, failed = 0;
    float *logits;
    uint64_t h = 0xcbf29ce484222325ull, ha = 0xcbf29ce484222325ull;
    struct timespec t0, t1;
    char path[4096];
    FILE *fpos, *flog;
#ifdef USE_TT
    pn_ik_tt *tt = NULL;
#endif

    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL.gguf TOKENS OUT POSITIONS [--threads N] [--bf16-moe] [--bf16-dense] [--bf16-attn MASK] "
                        "[--sum-order N] [--probe-attn FLAGS] [--mix-card] [--shadow FILE] [--replay] [--card] [--dense] "
                        "[--topn N] [--attn] [--proj] [--pre]\n", argv[0]);
        return 2;
    }
    positions = atoi(argv[4]);
    m = pn_ik_model_load(argv[1]);
    if (!m || positions <= 0)
        return 1;
    for (int a = 5; a < argc; a++) {
        if (strcmp(argv[a], "--threads") == 0 && a + 1 < argc)
            threads = atoi(argv[++a]);
        else if (strcmp(argv[a], "--bf16-moe") == 0)
            m->moe_bf16 = 1;
        else if (strcmp(argv[a], "--bf16-dense") == 0)
            m->dense_bf16 = 1;
        else if (strcmp(argv[a], "--bf16-attn") == 0 && a + 1 < argc)
            m->attn_bf16 = (unsigned)strtoul(argv[++a], NULL, 0) & (PN_IK_ATTN_BF16_ALL | PN_IK_ATTN_FLASH);
        else if (strcmp(argv[a], "--sum-order") == 0 && a + 1 < argc) {
            unsigned ord = (unsigned)strtoul(argv[++a], NULL, 0);

            if (ord >= PN_IK_SUM_ORDERS)
                return fprintf(stderr, "sum-order %u is not in 0..%u\n", ord, PN_IK_SUM_ORDERS - 1), 2;
            m->attn_order = ord;
        }
        else if (strcmp(argv[a], "--probe-attn") == 0 && a + 1 < argc)
            m->probe_attn = (unsigned)strtoul(argv[++a], NULL, 0);
        else if (strcmp(argv[a], "--mix-card") == 0)
            m->mix_card = 1;
        else if (strcmp(argv[a], "--stream") == 0 && a + 1 < argc)
            stream = atoi(argv[++a]);
        else if (strcmp(argv[a], "--shadow") == 0 && a + 1 < argc) {
            if (!(shadow = fopen(argv[++a], "wb")))
                return fprintf(stderr, "cannot write %s\n", argv[a]), 1;
        }
        else if (strcmp(argv[a], "--card") == 0)
            card = 1;
        else if (strcmp(argv[a], "--replay") == 0)
            replay = 1;
        else if (strcmp(argv[a], "--dense") == 0)
            dense = 1;
        else if (strcmp(argv[a], "--topn") == 0 && a + 1 < argc)
            topn = atoi(argv[++a]);
        else if (strcmp(argv[a], "--attn") == 0)
            attn = 1;
        else if (strcmp(argv[a], "--proj") == 0)
            proj = 1;
        else if (strcmp(argv[a], "--pre") == 0)
            pre = 1;
        else
            return fprintf(stderr, "unknown option %s\n", argv[a]), 2;
    }
#ifdef USE_THREADS
    fw_pool *pool = threads > 1 ? fw_pool_new(threads) : NULL;
    pn_qmv_set_pool(pool);
#else
    (void)threads;
#endif
    if (card) {
#ifdef USE_TT
        const char *fttw = getenv("PN_FTTW_ORACLE");

        if (m->moe_bf16 || m->dense_bf16 || m->attn_bf16 || m->probe_attn || m->mix_card || (topn && (!dense || topn > PN_IK_HEAD_MAX_N)) ||
            !(tt = pn_ik_tt_open(m, fttw, dense ? PN_IK_TT_DENSE | (topn ? PN_IK_TT_HEAD : 0u) : 0u)))
            return fprintf(stderr, "--card: needs PN_FTTW_ORACLE, no --bf16-*, --topn 1-64 only with --dense, and the "
                                   "card\n"), 1;
        m->head_topn = topn;
        if (pre && !proj)
            return fprintf(stderr, "--pre: needs --attn --proj\n"), 1;
        if (attn && (!dense || pn_ik_tt_attention(tt, positions + 1, pre) != 0))
            return fprintf(stderr, "--attn: needs --dense and the card's attention to arm\n"), 1;
        if (proj && (!attn || pn_ik_tt_projections(tt) != 0))
            return fprintf(stderr, "--proj: needs --attn and the projections to arm\n"), 1;
        if (stream && (!pre || pn_ik_tt_stream(tt, stream) != 0))
            return fprintf(stderr, "--stream: needs --pre and the stream to arm\n"), 1;
#else
        return fprintf(stderr, "--card: built without USE_TT\n"), 2;
#endif
        if (shadow)
            return fprintf(stderr, "--shadow: CPU only\n"), 2;
    } else if (topn || attn || proj || pre || stream) {
        return fprintf(stderr, "--topn / --attn: need --card --dense\n"), 2;
    }
    if (replay) {
#ifdef USE_TT
        if (!shadow || card || !(tt = pn_ik_tt_open(m, getenv("PN_FTTW_ORACLE"), 0u)) || pn_ik_tt_replay(tt) != 0)
            return fprintf(stderr, "--replay: needs --shadow, no --card, PN_FTTW_ORACLE and the card\n"), 1;
#else
        return fprintf(stderr, "--replay: built without USE_TT\n"), 2;
#endif
    }
    tokens = inkling2_tokens(m, argv[2], &n);
    if (!tokens || n == 0)
        return fprintf(stderr, "no tokens in %s\n", argv[2]), 1;
    if (positions > n)
        positions = n;
    route.k = m->hp.n_expert_used;
    logits = malloc((size_t)m->hp.vocab * sizeof(float));
    s = pn_ik_state_new(m, positions + 1);
    snprintf(path, sizeof path, "%s.pos.bin", argv[3]);
    fpos = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.logits.f32", argv[3]);
    flog = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.routing.bin", argv[3]);
    route.f = fopen(path, "wb");
    if (route.k > MAX_K || !logits || !s || !fpos || !flog || !route.f)
        return fprintf(stderr, "setup failed\n"), 1;
    pn_ik_set_trace(on_trace, &route);
    pn_ik_set_shadow(shadow);
    pn_ik_set_profile(getenv("PN_IK_PROFILE") != NULL);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int p = 0; p < positions && !failed; p++) {
        pos_record rec;

        memset(&rec, 0, sizeof(rec));
        rec.position = p;
        rec.input_token = tokens[p];
        rec.target_token = p + 1 < n ? tokens[p + 1] : -1;
        if (tokens[p] < 0 || tokens[p] >= m->hp.vocab || pn_ik_step(m, s, tokens[p], logits) != 0) {
            fprintf(stderr, "position %d (id %d): the forward failed\n", p, tokens[p]);
            failed = 1;
            break;
        }
        flush_route(&route);
        fill_record(logits, m->hp.vocab, &rec);
        failed |= fwrite(&rec, sizeof(rec), 1, fpos) != 1;
        failed |= fwrite(logits, sizeof(float), (size_t)m->hp.vocab, flog) != (size_t)m->hp.vocab;
        for (size_t i = 0; i < (size_t)m->hp.vocab * sizeof(float); i++)
            h = (h ^ ((const unsigned char *)logits)[i]) * 0x100000001b3ull;
        for (size_t i = 0; i < sizeof(rec.argmax); i++)
            ha = (ha ^ ((const unsigned char *)&rec.argmax)[i]) * 0x100000001b3ull;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "position %d: argmax %d target %d, %.3f tok/s\n", p, rec.argmax, rec.target_token,
                (p + 1) / ((double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec)));
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    pn_ik_set_trace(NULL, NULL);
    pn_ik_set_shadow(NULL);
    if (shadow)
        failed |= fclose(shadow) != 0;
    failed |= route.bad | (fclose(fpos) != 0) | (fclose(flog) != 0) | (fclose(route.f) != 0);
    if (m->attn_bf16)
        printf("attention floor: bf16 mask %u sum-order %u\n", m->attn_bf16, m->attn_order);
    if (m->probe_attn)
        printf("attention: probe flags %u\n", m->probe_attn);
    if (m->mix_card)
        printf("depth mixes: the card stream's arithmetic\n");
    if (stream)
        printf("the residual stream on the card (%s)\n", stream == 2 ? "mode 2: the MoE's conv too" : "mode 1");
    printf("positions %d, %s%s%s%s, %.3f tok/s, logits fnv64 %016llx, argmax fnv64 %016llx: %s\n", positions,
           card ? (dense ? "card MoE + dense" : "card MoE") : "CPU",
           topn && attn ? (pre ? " + head top-N + the whole visit" : proj ? " + head top-N + attention + projections"
                                                                          : " + head top-N + attention")
                        : topn ? " + head top-N" : attn ? " + attention" : "",
           m->moe_bf16 ? " (bf16-operand MoE)" : "", m->dense_bf16 ? " (bf16-operand dense)" : "",
           positions / ((double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec)),
           (unsigned long long)h, (unsigned long long)ha, failed ? "FAIL" : "ok");
    pn_ik_profile_report(stderr, positions);
    pn_ik_set_profile(0);
#ifdef USE_TT
    pn_ik_tt_report(tt, positions);
    pn_ik_tt_close(tt);
#endif
    pn_ik_state_free(s);
    pn_ik_model_free(m);
    free(logits);
    free(tokens);
    return failed;
}
