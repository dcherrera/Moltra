/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file test_tt_inkling_moe.c
 * @brief Inkling-2-Mini on p150, plan 1.7 on the card: Pantheon's MoE block (pn_tt_moe) in NVFP4 +
 *   sigmoid mode, on real core groups of 1 / 8 / 48 / 64 expert members.
 *
 * One layer of Inkling's shape (hidden 2304, 128 experts top-8, expert ff 1152), random: a bf16
 * router with its side block (bias, T2, T13 in the release's ranges) and 128 NVFP4 experts (every
 * e2m1 code, S over the release's 0x4c..0x7e), placed through pn_tt_moe_place_router_sigmoid_from
 * and pn_tt_moe_place_nvfp4_experts_from (the combined w13 + w2 stack, one stride). Per member count,
 * 3 rounds of fresh activations: route, gate/up PAIRS (T13 + softcapped SwiGLU on the card), then the
 * down K-concat over a host-staged A = bf16(act x bf16(w T2)) (the card's scale multiply is the
 * model's; the down's input is the same bytes for every member count).
 *
 * GATES
 *   - route: the slot (8 indices, 8 folded weights) == ft_moe_route.h SIGMOID MODE on the host over
 *     the card's own fp32 logits, BIT for bit, every round and member count;
 *   - member split: act (8 x 1152) and down output (2304) BYTE-IDENTICAL to the 1-member run, every
 *     round; the gate/up and down descriptor split may not change a byte;
 *   - sanity (1 member, not the gate): act within 2^-7 of max |ref| of a host fp64 act over the
 *     decoded experts; down within 2^-7 relative L2 of a host fp64 down over the staged A.
 * MXFP8 (plan 1.3): a second layer of 128 MXFP8 experts (Inkling L20-23's format: every e4m3 code but the
 *   NaNs, so every subnormal; ue8m0 122..130) placed by pn_tt_moe_place_mxfp8_experts_from at the block's
 *   mx_stride, run after the NVFP4 layer every round on the SAME members (one residency, both formats) and
 *   the same routing; it takes the same gates (member split byte-identical, fp64 sanity).
 * REDS (`--red NAME`, the runner sets PN_TT_RED=NAME; 8 members, round 0, must DIFFER from the green
 *   run's saved bytes): moe_stride_off (NVFP4 layer only), moe_mx_stride_off (MXFP8 layer only),
 *   moe_idx_shift, moe_down_offset, nvfp4_lut_bit.
 *
 * Usage (tests/run_tt_inkling_moe.sh builds the programs and probes the cores):
 *   PN_TT_PROGRAM_DIR=<prog> PN_TT_DISPATCH=oneshot tests/test_tt_inkling_moe --save green.bin
 *   PN_TT_RED=moe_stride_off ... tests/test_tt_inkling_moe --red moe_stride_off --green green.bin
 *
 * @status New 2026-12-16 (Inkling p150 plan 1.7); MXFP8 layer 2026-12-16 (plan 1.3).
 * @issues None
 * @todo None
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef USE_TT

int main(void)
{
    fprintf(stderr, "test_tt_inkling_moe: built without USE_TT — nothing to do\n");
    return 0;
}

#else

#include "../src/accel/tt/pn_tt_device_internal.h"
#include "../src/accel/tt/pn_tt_moe.h"
#include "tt/convert/ft_mxfp8.h"
#include "tt/convert/ft_nvfp4.h"
#include "tt/kernels/ft_moe_route.h"
#include "tt/kernels/resident_matmul_moe_protocol.h"

#define HIDDEN 2304u
#define HT (HIDDEN / 32u)  /* 72 */
#define EXPERTS 128u
#define TOPK 8u
#define FF 1152u
#define E (FF / 32u)       /* 36 */
#define NV FT_NVFP4_TILE_BYTES
#define MX FT_TT_MXFP8_DRAM_TILE_BYTES
#define W13_TILES (HT * 2u * E) /* 5184 */
#define W2_TILES (E * HT)       /* 2592 */
#define ACT_VALUES (TOPK * FF)
#define ROUNDS 3u
#define ROUTE_SCALE 0x41000000u /* 8.0f */
#define SANITY 0.0078125        /* 2^-7 */

static const uint32_t k_members[] = { 1u, 8u, 48u, 64u };
#define CONFIGS (sizeof(k_members) / sizeof(k_members[0]))

typedef struct {
    unsigned char *w13, *w2;     /* EXPERTS x tiles, expert-major */
    unsigned char *mx13, *mx2;   /* the MXFP8 layer: EXPERTS x tiles x 1056 B, per-column grouping */
    uint16_t router[HT * (EXPERTS / 32u) * 1024u];
    float bias[EXPERTS], t2[EXPERTS], t13[EXPERTS];
    float normed[ROUNDS][HIDDEN];
} layer;

typedef struct {
    uint32_t index[TOPK];
    float weight[TOPK];
    float act[ACT_VALUES];
    float out[HIDDEN];
    float mx_act[ACT_VALUES]; /* the MXFP8 layer, same routing */
    float mx_out[HIDDEN];
} round_bytes;

static uint32_t g_state = 0x13579BDFu;
static int g_fail;

static uint32_t next(void)
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 17;
    g_state ^= g_state << 5;
    return g_state;
}

static float uniform(void)
{
    return (float)(next() >> 8) * (1.0f / 16777216.0f);
}

static uint32_t bits_of(float f)
{
    uint32_t b;

    memcpy(&b, &f, 4);
    return b;
}

static float float_of(uint32_t b)
{
    float f;

    memcpy(&f, &b, 4);
    return f;
}

/** bf16 round to nearest even, as a float. */
static float bf16_round(float f)
{
    uint32_t b = bits_of(f);

    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    return float_of(b);
}

static void check(const char *what, int ok, const char *detail)
{
    printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what, detail && *detail ? " — " : "", detail ? detail : "");
    if (!ok)
        g_fail = 1;
}

static uint32_t face_index(uint32_t row, uint32_t col)
{
    return ((row / 16u) * 2u + col / 16u) * 256u + (row % 16u) * 16u + col % 16u;
}

/** Fixed-seed layer: identical bytes in every process (the reds compare against the green run). */
static int make_layer(layer *l)
{
    const size_t w13_bytes = (size_t)EXPERTS * W13_TILES * NV, w2_bytes = (size_t)EXPERTS * W2_TILES * NV;

    g_state = 0x13579BDFu;
    l->w13 = malloc(w13_bytes);
    l->w2 = malloc(w2_bytes);
    if (!l->w13 || !l->w2)
        return -1;
    for (int which = 0; which < 2; which++) {
        unsigned char *p = which ? l->w2 : l->w13;
        const size_t tiles = which ? (size_t)EXPERTS * W2_TILES : (size_t)EXPERTS * W13_TILES;

        for (size_t t = 0; t < tiles; t++, p += NV) {
            for (uint32_t i = 0; i < FT_NVFP4_TILE_SCALE_BYTES; i++)
                p[i] = (unsigned char)(0x4Cu + next() % 51u); /* 0x4c..0x7e */
            for (uint32_t i = FT_NVFP4_TILE_SCALE_BYTES; i < NV; i += 4u) {
                const uint32_t r = next();

                memcpy(p + i, &r, 4);
            }
        }
    }
    /* Router W [HIDDEN x EXPERTS], bf16-exact, logits ~ N(0, 1); N-major tiles. */
    for (uint32_t k = 0; k < HIDDEN; k++)
        for (uint32_t n = 0; n < EXPERTS; n++) {
            const float w = bf16_round((uniform() + uniform() + uniform() - 1.5f) *
                                       (2.0f / sqrtf((float)HIDDEN)));
            const uint32_t tile = (n / 32u) * HT + k / 32u;

            l->router[tile * 1024u + face_index(k % 32u, n % 32u)] = (uint16_t)(bits_of(w) >> 16);
        }
    for (uint32_t e = 0; e < EXPERTS; e++) {
        l->bias[e] = (uniform() - 0.5f) * 0.1f;
        l->t2[e] = 1e-4f * (0.4f + 2.6f * uniform());
        l->t13[e] = 1e-4f * (0.4f + 2.6f * uniform());
    }
    for (uint32_t r = 0; r < ROUNDS; r++)
        for (uint32_t k = 0; k < HIDDEN; k++)
            l->normed[r][k] = bf16_round((uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7f);
    /* MXFP8 layer: per column of kt tiles, kt x 1024 e4m3 bytes (no NaN) then kt x 32 ue8m0 scales. */
    l->mx13 = malloc((size_t)EXPERTS * W13_TILES * MX);
    l->mx2 = malloc((size_t)EXPERTS * W2_TILES * MX);
    if (!l->mx13 || !l->mx2)
        return -1;
    for (int which = 0; which < 2; which++) {
        unsigned char *p = which ? l->mx2 : l->mx13;
        const uint32_t kt = which ? E : HT;
        const size_t columns = which ? (size_t)EXPERTS * HT : (size_t)EXPERTS * 2u * E;

        for (size_t c = 0; c < columns; c++, p += (size_t)kt * MX) {
            for (size_t i = 0; i < (size_t)kt * FT_MXFP8_TILE_DATA_BYTES; i++) {
                const unsigned char v = (unsigned char)next();

                p[i] = (v & 0x7Fu) == 0x7Fu ? (unsigned char)(v ^ 1u) : v;
            }
            for (size_t i = 0; i < (size_t)kt * FT_MXFP8_TILE_SCALE_BYTES; i++)
                p[(size_t)kt * FT_MXFP8_TILE_DATA_BYTES + i] = (unsigned char)(122u + next() % 9u);
        }
    }
    return 0;
}

/** Expert `e`'s matrix (w13: 2304 x 2304, w2: 2304 x 1152) decoded to floats, [out][in]; `mx`: MXFP8. */
static int decode_expert(const unsigned char *stack, bool mx, uint32_t e, uint32_t kt_n, uint32_t nt_n,
                         float *out)
{
    const size_t tiles = (size_t)kt_n * nt_n;
    uint16_t *bf = malloc(tiles * 2048u);
    const uint32_t in = kt_n * 32u;
    int bad = !bf;

    if (!bad && !mx)
        bad = ft_nvfp4_expand_tiles(stack + (size_t)e * tiles * NV, tiles, bf) != FT_NVFP4_OK;
    for (uint32_t nt = 0; !bad && mx && nt < nt_n; nt++) {
        const unsigned char *column = stack + ((size_t)e * tiles + (size_t)nt * kt_n) * MX;

        bad = ft_mxfp8_expand_tiles(column, column + (size_t)kt_n * FT_MXFP8_TILE_DATA_BYTES, kt_n,
                                    bf + (size_t)nt * kt_n * 1024u) != FT_MXFP8_OK;
    }
    if (bad) {
        free(bf);
        return -1;
    }
    for (uint32_t nt = 0; nt < nt_n; nt++)
        for (uint32_t kt = 0; kt < kt_n; kt++) {
            const uint16_t *tile = bf + ((size_t)nt * kt_n + kt) * 1024u;

            for (uint32_t r = 0; r < 32u; r++)
                for (uint32_t c = 0; c < 32u; c++)
                    out[(size_t)(nt * 32u + r) * in + kt * 32u + c] =
                        float_of((uint32_t)tile[face_index(r, c)] << 16);
        }
    free(bf);
    return 0;
}

/** Host route over the card's own logits (ft_moe_route.h SIGMOID MODE, T2 folded). */
static void host_route(const layer *l, const float *logits, uint32_t *index, uint32_t *weight)
{
    ftmr_top top;

    ftmr_init(&top, TOPK);
    for (uint32_t c = 0; c < EXPERTS; c++)
        ftmr_sigmoid_offer(&top, c, bits_of(logits[c]), bits_of(l->bias[c]), 0u);
    ftmr_sigmoid_weights(&top, 0u, ROUTE_SCALE, index, weight);
    for (uint32_t r = 0; r < top.count; r++)
        weight[r] = ft_det_mul(weight[r], bits_of(l->t2[index[r]]));
}

/** Host fp64 act of one round over the chosen experts (the NVFP4 layer, or the MXFP8 one) vs the card's. */
static double sanity_act(const layer *l, bool mx, uint32_t round, const round_bytes *b, float *w13)
{
    const float *card_act = mx ? b->mx_act : b->act;
    double worst = 0.0, top = 0.0;

    for (uint32_t r = 0; r < TOPK; r++) {
        if (decode_expert(mx ? l->mx13 : l->w13, mx, b->index[r], HT, 2u * E, w13) != 0)
            return 1e9;
        for (uint32_t j = 0; j < FF; j++) {
            double g = 0.0, u = 0.0, gt, ut, act;

            for (uint32_t k = 0; k < HIDDEN; k++) {
                g += (double)l->normed[round][k] * w13[(size_t)j * HIDDEN + k];
                u += (double)l->normed[round][k] * w13[(size_t)(FF + j) * HIDDEN + k];
            }
            gt = g * l->t13[b->index[r]];
            ut = u * l->t13[b->index[r]];
            act = 4.0 * tanh(gt / 4.0) / (1.0 + exp(-gt)) * 25.0 * tanh(ut / 25.0);
            if (fabs(act) > top)
                top = fabs(act);
            if (fabs(act - card_act[r * FF + j]) > worst)
                worst = fabs(act - card_act[r * FF + j]);
        }
    }
    return top > 0.0 ? worst / top : 1e9;
}

static double sanity_down(const layer *l, bool mx, const round_bytes *b, const float *scaled, float *w2)
{
    const float *card_out = mx ? b->mx_out : b->out;
    double *ref = calloc(HIDDEN, sizeof(double)), err = 0.0, norm = 0.0;

    if (!ref)
        return 1e9;
    for (uint32_t r = 0; r < TOPK; r++) {
        if (decode_expert(mx ? l->mx2 : l->w2, mx, b->index[r], E, HT, w2) != 0) {
            free(ref);
            return 1e9;
        }
        for (uint32_t i = 0; i < HIDDEN; i++)
            for (uint32_t k = 0; k < FF; k++)
                ref[i] += (double)scaled[r * FF + k] * w2[(size_t)i * FF + k];
    }
    for (uint32_t i = 0; i < HIDDEN; i++) {
        err += (ref[i] - card_out[i]) * (ref[i] - card_out[i]);
        norm += ref[i] * ref[i];
    }
    free(ref);
    return norm > 0.0 ? sqrt(err / norm) : 1e9;
}

/** The staged down A: bf16(act x bf16(slot weight)), rank-ordered (the router's strip values). */
static void stage_scaled(const round_bytes *b, bool mx, float *scaled)
{
    const float *act = mx ? b->mx_act : b->act;

    for (uint32_t r = 0; r < TOPK; r++) {
        const float w = bf16_round(b->weight[r]);

        for (uint32_t k = 0; k < FF; k++)
            scaled[r * FF + k] = bf16_round(act[r * FF + k] * w);
    }
}

typedef struct {
    pn_tt_moe_stack gate_up, down;
    pn_tt_moe_stack mx_gate_up, mx_down; /* the MXFP8 layer */
    pn_tt_moe_router router;
    pn_tt_activation normed, act, scaled, out;
} card;

/** One member count: arm, ROUNDS rounds, release. `route_ok` counts the rounds whose slot matched. */
static int run_config(pn_tt_device *device, const layer *l, card *c, uint32_t members, uint32_t rounds,
                      round_bytes *out, uint32_t *route_ok)
{
    pn_tt_moe_shape shape;
    char value[512];
    float logits[(EXPERTS / 32u + 1u) * 32u];
    float *scaled = malloc(ACT_VALUES * sizeof(float));
    const char *step = "arm";
    uint32_t round = 0u;

    if (!scaled)
        return -1;
    memset(&shape, 0, sizeof(shape));
    shape.hidden_tiles = HT;
    shape.experts = EXPERTS;
    shape.k = TOPK;
    shape.expert_tiles = E;
    shape.stride = c->gate_up.stride;
    shape.format = PN_TT_MOE_FORMAT_NVFP4;
    shape.route_scale = ROUTE_SCALE;
    shape.mx_stride = c->mx_gate_up.stride;
    /* The core LIST, read fresh at every arm: PN_TT_MOE_CORES goes through the cached env reader and would keep
     * the first value for every member count. */
    value[0] = '\0';
    for (uint32_t m = 0; m < members; m++)
        snprintf(value + strlen(value), sizeof(value) - strlen(value), m ? ",%u" : "%u", m);
    setenv("PN_TT_MOE_CORE_LIST", value, 1);
    if (pn_tt_moe_arm(device, &shape) != 0) {
        fprintf(stderr, "test_tt_inkling_moe: the MoE block did not arm at %u members\n", members);
        free(scaled);
        return -1;
    }
    if (pn_tt_moe_member_count(device) != members) {
        fprintf(stderr, "test_tt_inkling_moe: asked for %u members, the block armed %u\n", members,
                pn_tt_moe_member_count(device));
        printf("FAIL armed member count — asked %u, armed %u\n", members, pn_tt_moe_member_count(device));
        pn_tt_moe_release(device);
        free(scaled);
        return -1;
    }
    printf("ok   armed member count — %u\n", members);
    *route_ok = 0u;
    for (uint32_t r = 0; r < rounds; r++, round++) {
        round_bytes *b = &out[r];
        uint32_t host_index[TOPK], host_weight[TOPK];
        int same = 1;

        if ((step = "upload normed", pn_tt_activation_upload(device, &c->normed, l->normed[r], HIDDEN)) != 0 ||
            (step = "route", pn_tt_moe_route(device, &c->router, &c->normed)) != 0 ||
            (step = "read slot", pn_tt_moe_read_slot(device, b->index, b->weight)) != 0 ||
            (step = "read logits", pn_tt_moe_read_logits(device, logits, (EXPERTS / 32u + 1u) * 32u)) != 0 ||
            (step = "gate/up issue", pn_tt_moe_gate_up_act(device, &c->gate_up, &c->normed, &c->act)) != 0 ||
            (step = "gate/up await", pn_tt_moe_await(device)) != 0 ||
            (step = "download act", pn_tt_activation_download(device, &c->act, b->act, ACT_VALUES)) != 0)
            goto fail;
        host_route(l, logits, host_index, host_weight);
        for (uint32_t k = 0; k < TOPK; k++)
            same &= host_index[k] == b->index[k] && host_weight[k] == bits_of(b->weight[k]);
        *route_ok += (uint32_t)same;
        stage_scaled(b, false, scaled);
        if ((step = "upload scaled", pn_tt_activation_upload(device, &c->scaled, scaled, ACT_VALUES)) != 0 ||
            (step = "down issue", pn_tt_moe_down(device, &c->down, &c->scaled, &c->out)) != 0 ||
            (step = "down await", pn_tt_moe_await(device)) != 0 ||
            (step = "download out", pn_tt_activation_download(device, &c->out, b->out, HIDDEN)) != 0)
            goto fail;
        /* The MXFP8 layer on the same members and routing. */
        if ((step = "MXFP8 gate/up issue",
             pn_tt_moe_gate_up_act(device, &c->mx_gate_up, &c->normed, &c->act)) != 0 ||
            (step = "MXFP8 gate/up await", pn_tt_moe_await(device)) != 0 ||
            (step = "MXFP8 download act",
             pn_tt_activation_download(device, &c->act, b->mx_act, ACT_VALUES)) != 0)
            goto fail;
        stage_scaled(b, true, scaled);
        if ((step = "MXFP8 upload scaled",
             pn_tt_activation_upload(device, &c->scaled, scaled, ACT_VALUES)) != 0 ||
            (step = "MXFP8 down issue", pn_tt_moe_down(device, &c->mx_down, &c->scaled, &c->out)) != 0 ||
            (step = "MXFP8 down await", pn_tt_moe_await(device)) != 0 ||
            (step = "MXFP8 download out", pn_tt_activation_download(device, &c->out, b->mx_out, HIDDEN)) != 0)
            goto fail;
        printf("     %2u members round %u: experts %u %u %u %u %u %u %u %u, act[0] %.6g, out[0] %.6g, "
               "MXFP8 act[0] %.6g, out[0] %.6g\n",
               members, r, b->index[0], b->index[1], b->index[2], b->index[3], b->index[4], b->index[5],
               b->index[6], b->index[7], b->act[0], b->out[0], b->mx_act[0], b->mx_out[0]);
    }
    pn_tt_moe_report(device, (double)rounds);
    pn_tt_moe_release(device);
    free(scaled);
    return 0;
fail:
    fprintf(stderr, "test_tt_inkling_moe: step '%s' failed at %u members, round %u\n", step, members, round);
    printf("     step '%s' failed at %u members, round %u\n", step, members, round);
    pn_tt_moe_release(device);
    free(scaled);
    return -1;
}

static int usage(void)
{
    fprintf(stderr, "usage: test_tt_inkling_moe --save GREEN.bin | --red NAME --green GREEN.bin\n");
    return 2;
}

int main(int argc, char **argv)
{
    const char *save = NULL, *green = NULL, *red = NULL;
    pn_tt_device *device = NULL;
    static layer l;
    static round_bytes runs[CONFIGS][ROUNDS];
    card c;
    int rc = 1;

    for (int a = 1; a < argc; a++) {
        if (a + 1 < argc && strcmp(argv[a], "--save") == 0)
            save = argv[++a];
        else if (a + 1 < argc && strcmp(argv[a], "--green") == 0)
            green = argv[++a];
        else if (a + 1 < argc && strcmp(argv[a], "--red") == 0)
            red = argv[++a];
        else
            return usage();
    }
    if (!(save && !red && !green) && !(red && green && !save))
        return usage();
    if (red && (!getenv("PN_TT_RED") || strcmp(getenv("PN_TT_RED"), red) != 0)) {
        fprintf(stderr, "test_tt_inkling_moe: --red %s needs PN_TT_RED=%s in the environment\n", red, red);
        return 2;
    }
    if (make_layer(&l) != 0 || pn_tt_device_open(0, &device) != 0 || !device) {
        fprintf(stderr, "test_tt_inkling_moe: setup failed\n");
        return 1;
    }
    memset(&c, 0, sizeof(c));
    /* No artifact: the host staging rows are sized from an artifact's extents at open, so size them here for the
     * widest strip this test moves (the 8 x 1152 act strip). pn_tt_device_close() frees them. */
    if (device->max_row_features < ACT_VALUES) {
        free(device->row_in);
        free(device->row_out);
        device->row_in = calloc(ACT_VALUES, sizeof(*device->row_in));
        device->row_out = calloc(ACT_VALUES, sizeof(*device->row_out));
        device->max_row_features = ACT_VALUES;
        if (!device->row_in || !device->row_out) {
            fprintf(stderr, "test_tt_inkling_moe: host rows\n");
            goto done;
        }
    }
    if (pn_tt_moe_place_router_sigmoid_from(device, l.router, HT, EXPERTS / 32u, EXPERTS, l.bias, l.t2, l.t13,
                                            &c.router) != 0 ||
        pn_tt_moe_place_nvfp4_experts_from(device, l.w13, l.w2, EXPERTS, HT, 2u * E, E, HT, &c.gate_up,
                                           &c.down) != 0 ||
        pn_tt_moe_place_mxfp8_experts_from(device, l.mx13, l.mx2, EXPERTS, HT, 2u * E, E, HT, &c.mx_gate_up,
                                           &c.mx_down) != 0 ||
        pn_tt_activation_alloc(device, HT, &c.normed) != 0 ||
        pn_tt_activation_alloc(device, TOPK * E, &c.act) != 0 ||
        pn_tt_activation_alloc(device, TOPK * E, &c.scaled) != 0 ||
        pn_tt_activation_alloc(device, HT, &c.out) != 0) {
        fprintf(stderr, "test_tt_inkling_moe: placement failed\n");
        goto done;
    }
    printf("== placed: router bank %u, combined NVFP4 stack bank %u at 0x%08x, stride %u B (w13 %u + w2 %u)\n",
           c.router.bank, c.gate_up.bank, c.gate_up.address, c.gate_up.stride, W13_TILES * NV, W2_TILES * NV);
    check("down base = stack base + w13 bytes, one stride", c.down.address == c.gate_up.address + W13_TILES * NV &&
          c.down.stride == c.gate_up.stride && c.gate_up.stride == (W13_TILES + W2_TILES) * NV, "");
    printf("== placed: combined MXFP8 stack bank %u at 0x%08x, stride %u B\n", c.mx_gate_up.bank,
           c.mx_gate_up.address, c.mx_gate_up.stride);
    check("MXFP8 stack: down = base + w13 bytes, stride (w13 + w2) x 1056, format MXFP8",
          c.mx_down.address == c.mx_gate_up.address + W13_TILES * MX &&
              c.mx_down.stride == c.mx_gate_up.stride && c.mx_gate_up.stride == (W13_TILES + W2_TILES) * MX &&
              c.mx_gate_up.format == PN_TT_MOE_FORMAT_MXFP8 && c.mx_down.format == PN_TT_MOE_FORMAT_MXFP8 &&
              c.gate_up.format == 0u,
          "");

    if (red) {
        static round_bytes good;
        round_bytes bad;
        uint32_t route_ok = 0u;
        FILE *f = fopen(green, "rb");
        int act_differs = 0, out_differs, mx_differs;

        if (!f || fread(&good, sizeof(good), 1, f) != 1) {
            fprintf(stderr, "test_tt_inkling_moe: cannot read %s\n", green);
            if (f)
                fclose(f);
            goto done;
        }
        fclose(f);
        printf("== RED %s (8 members, round 0)\n", red);
        if (run_config(device, &l, &c, 8u, 1u, &bad, &route_ok) != 0) {
            printf("ok   RED %s: a descriptor failed (counts as DIFFERS)\n", red);
            rc = 0;
            goto done;
        }
        act_differs = memcmp(good.act, bad.act, sizeof(good.act)) != 0;
        out_differs = memcmp(good.out, bad.out, sizeof(good.out)) != 0;
        mx_differs = memcmp(good.mx_act, bad.mx_act, sizeof(good.mx_act)) != 0 ||
                     memcmp(good.mx_out, bad.mx_out, sizeof(good.mx_out)) != 0;
        printf("     RED %s: NVFP4 act %s, NVFP4 out %s, MXFP8 layer %s\n", red, act_differs ? "differs" : "same",
               out_differs ? "differs" : "same", mx_differs ? "differs" : "same");
        check("RED: the MoE output DIFFERS from green", act_differs || out_differs || mx_differs,
              act_differs ? "act differs" : (out_differs ? "act same, down output differs" :
                                             (mx_differs ? "NVFP4 same, MXFP8 layer differs" : "IDENTICAL")));
        /* The strides are separate: each stride red moves its own layer only. */
        if (strcmp(red, "moe_stride_off") == 0)
            check("RED moe_stride_off moves the NVFP4 layer only", (act_differs || out_differs) && !mx_differs,
                  "");
        if (strcmp(red, "moe_mx_stride_off") == 0)
            check("RED moe_mx_stride_off moves the MXFP8 layer only",
                  mx_differs && !act_differs && !out_differs, "");
        rc = g_fail;
        goto done;
    }

    for (uint32_t i = 0; i < CONFIGS; i++) {
        uint32_t route_ok = 0u;
        char detail[96];

        printf("== %u members\n", k_members[i]);
        if (run_config(device, &l, &c, k_members[i], ROUNDS, runs[i], &route_ok) != 0) {
            check("member count runs", 0, "");
            goto done;
        }
        snprintf(detail, sizeof(detail), "%u / %u rounds", route_ok, ROUNDS);
        check("route slot == host ft_moe_route.h over the card's logits, bit for bit", route_ok == ROUNDS,
              detail);
        if (i > 0u)
            for (uint32_t r = 0; r < ROUNDS; r++) {
                const int act_same = memcmp(runs[i][r].act, runs[0][r].act, sizeof(runs[0][r].act)) == 0;
                const int out_same = memcmp(runs[i][r].out, runs[0][r].out, sizeof(runs[0][r].out)) == 0;
                const int mx_same =
                    memcmp(runs[i][r].mx_act, runs[0][r].mx_act, sizeof(runs[0][r].mx_act)) == 0 &&
                    memcmp(runs[i][r].mx_out, runs[0][r].mx_out, sizeof(runs[0][r].mx_out)) == 0;

                snprintf(detail, sizeof(detail), "%u members round %u: act %s, out %s, MXFP8 %s", k_members[i],
                         r, act_same ? "identical" : "DIFFERS", out_same ? "identical" : "DIFFERS",
                         mx_same ? "identical" : "DIFFERS");
                check("member split: bytes == 1 member", act_same && out_same && mx_same, detail);
            }
    }
    {
        float *w = malloc((size_t)HIDDEN * HIDDEN * sizeof(float));
        float *scaled = malloc(ACT_VALUES * sizeof(float));
        char detail[96];

        if (!w || !scaled) {
            free(w);
            free(scaled);
            goto done;
        }
        for (uint32_t r = 0; r < ROUNDS; r++)
            for (int mx = 0; mx < 2; mx++) {
                const double act = sanity_act(&l, mx != 0, r, &runs[0][r], w);
                double down;

                stage_scaled(&runs[0][r], mx != 0, scaled);
                down = sanity_down(&l, mx != 0, &runs[0][r], scaled, w);
                snprintf(detail, sizeof(detail), "%s round %u: act %.3e of max, down relL2 %.3e",
                         mx ? "MXFP8" : "NVFP4", r, act, down);
                check("sanity vs host fp64 (bar 2^-7)", act <= SANITY && down <= SANITY, detail);
            }
        free(w);
        free(scaled);
    }
    {
        /* The reds' reference: the 8-member run's round 0. */
        FILE *f = fopen(save, "wb");

        check("green bytes saved", f && fwrite(&runs[1][0], sizeof(runs[1][0]), 1, f) == 1, save);
        if (f)
            fclose(f);
    }
    rc = g_fail;
done:
    pn_tt_device_close(device);
    free(l.w13);
    free(l.w2);
    free(l.mx13);
    free(l.mx2);
    printf("%s\n", rc == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
    return rc;
}

#endif /* USE_TT */
