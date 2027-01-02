/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   pn_tt_ikattn.c
 * @brief  Inkling 2's attention on the card (see pn_tt_ikattn.h).
 * @status New 2026-12-18.
 * @issues See pn_tt_ikattn.h.
 * @todo   None
 */
#ifdef USE_TT

#include "pn_tt_ikattn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pn_tt_core_list.h"
#include "pn_tt_device_internal.h"
#include "tt/convert/ft_float_convert.h"
#include "tt/ft_tt_op_ikattn.h"
#include "tt/ft_tt_op_memory.h"
#include "tt/ft_tt_tilize.h"

#define IKATTN_PROGRAM "ikattn"
#define IKATTN_PRE_PROGRAM "ikattn_pre"
#define IKATTN_CORES_ENV "PN_IK_TT_ATTN_CORES"
#define IKATTN_CORES_DEFAULT "50-57" /* free beside the MoE (0-47), the eltwise split (48, 49, 58-62, 112), the dense members (71, 96-110) */
/* a split arm's parts 1.. (part p of group g on entry p x kv_heads + g): clear of every role's core (the ikres 63,
 * eltwise 58-62 / 73, reduce 72 / 88-89, router 87, render 85-86, head norm 91, dense 96-111); a collision is refused
 * by name (pn_tt_prepare_family_on_core) */
#define IKATTN_CORES_SPLIT_DEFAULT "50-57,120-135"
#define IKATTN_BLOCK_ENV "PN_IK_TT_ATTN_BLOCK"
#define IKATTN_SPLIT_ENV "PN_IK_TT_ATTN_SPLIT"
/* The descriptor's fixed costs (foundry resident_ikattn_protocol.h): only the live blocks run; the pre-ops' reads under
 * one barrier; CB_Q / CB_R / CB_SEED's zeros and constants once a residency. Each 0 or 1, default 0. */
#define IKATTN_LIVE_ENV "PN_IK_TT_ATTN_LIVE"
#define IKATTN_BATCH_ENV "PN_IK_TT_ATTN_BATCH"
#define IKATTN_ONCE_ENV "PN_IK_TT_ATTN_ONCE"
#define IKATTN_ROLES_ENV "PN_IK_TT_ATTN_ROLES" /* 0 or 1, default 0: the group's pre-ops by role (pre, split 3) */
#define IKATTN_MAX_GROUPS 32u /* members (kv_heads x split) */
#define IKATTN_MAX_LAYERS 64u

typedef struct {
    uint32_t bank, address; /* the constants operand: the standard tiles, the table, then the pre-ops' constants */
    int64_t d_at_row0;
    uint32_t window;
    uint32_t pre_offset;    /* bytes from `address` (64-aligned); 0 when the arm has no pre-ops */
} ikattn_layer;

typedef struct {
    ft_tt_buffer k, v, hist; /* hist (pre): a ring of 6 rows x head_dim fp32 a member (kv_heads x split) */
} ikattn_slot;

struct pn_tt_ikattn {
    pn_tt_device *device;
    uint32_t q_heads, kv_heads, head_dim, q_rows, dim_tiles, block_tiles, slots, layers;
    uint32_t split, members;          /* members per KV group (PN_IK_TT_ATTN_SPLIT), kv_heads x split */
    uint32_t flags, reds;             /* every descriptor's FT_TT_OP_IKATTN_FLAG_LIVE / _BATCH / _ONCE, test reds */
    int roles;                        /* PN_IK_TT_ATTN_ROLES on a pre arm at split 3: FT_TT_OP_IKATTN_FLAG_ROLES */
    int pre;
    ft_tt_kv_cache_layout layout;
    pn_tt_residency member[IKATTN_MAX_GROUPS];
    uint32_t core[IKATTN_MAX_GROUPS]; /* member m's core, for its re-arm */
    pn_tt_ikattn_member plan[IKATTN_MAX_GROUPS];
    uint64_t rearms;                  /* members re-armed after an idle retire (a serve between requests) */
    ikattn_layer layer[IKATTN_MAX_LAYERS];
    ikattn_slot *slot;
    uint16_t *row; /* one K or V row as bf16 */
    uint64_t runs, appends;
    double run_s, append_s;
    int pending;        /* a gated run went out unawaited (pn_tt_ikattn_run_pre_gated): a settle owes it */
    uint64_t hand_offs; /* gated runs proven by their consumer */
};

static double ik_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* The constants operand of one stored layer: the plain op's standard tiles, then its bias table (rows of distance
 * d_at_row0 - w; ft_tt_op_ikattn.h). */
static int ikattn_place_layer(pn_tt_ikattn *a, uint32_t il, const pn_tt_ikattn_layer *src) {
    const size_t std_bytes = (size_t)FT_TT_OP_ATTENTION_CONST_TILES * PN_TT_TILE_BF16;
    ikattn_layer *L = &a->layer[il];
    uint32_t rows;
    size_t bytes;
    uint16_t *host;
    ft_tt_buffer buffer;
    int rc;

    const uint32_t kd = a->kv_heads * a->head_dim, qd = a->q_heads * a->head_dim;
    size_t table_end;

    L->window = src->window;
    L->d_at_row0 = src->window ? (int64_t)src->window + 32 : (int64_t)a->layout.capacity_positions;
    rows = (uint32_t)L->d_at_row0 + 2u * a->block_tiles * PN_TT_TILE_DIM + 64u;
    table_end = (std_bytes + (size_t)rows * FT_TT_OP_IKATTN_BIAS_ROW_BYTES + 63u) & ~(size_t)63u;
    bytes = table_end + (a->pre ? ft_tt_op_ikattn_pre_bytes(kd, qd, a->q_heads) : 0u);
    L->pre_offset = a->pre ? (uint32_t)table_end : 0u;
    host = calloc(1, bytes);
    if (!host)
        return -1;
    rc = ft_tt_op_attention_build_constants(a->head_dim, PN_TT_TILE_BF16, host, std_bytes) != FT_TT_OK ? -1 : 0;
    if (rc == 0) {
        ft_tt_op_ikattn_build_table(src->rel_bias, src->rel_rows, src->window, L->d_at_row0, rows,
                                    (uint16_t *)((unsigned char *)host + std_bytes));
        if (a->pre)
            ft_tt_op_ikattn_build_pre(src->qk_clip, src->rel_clip, src->eps, src->k_conv, src->v_conv, src->q_clip,
                                      src->rel_clip_scale, kd, qd, a->q_heads, (unsigned char *)host + table_end);
        rc = pn_tt_dram_alloc_any(a->device, bytes, &buffer);
    }
    if (rc == 0) {
        L->bank = buffer.logical_bank;
        L->address = (uint32_t)buffer.address;
        rc = pn_tt_write_dram(a->device, L->bank, L->address, host, bytes);
    }
    free(host);
    return rc;
}

/* Every descriptor's flags from the environment, and their reds. RED PROOF `ikattn_live_late`: with the live blocks,
 * the window read one block late (the live block's place taken by an all-dead one); `ikattn_once_sink`: with once,
 * the sinks written once with the constants. */
static void ikattn_flags(pn_tt_ikattn *a) {
    a->flags = a->reds = 0u;
    if (pn_tt_env_u32(IKATTN_LIVE_ENV, 0u)) {
        a->flags |= FT_TT_OP_IKATTN_FLAG_LIVE;
        a->reds |= pn_tt_red("ikattn_live_late") ? FT_TT_OP_IKATTN_RED_LIVE : 0u;
    }
    if (pn_tt_env_u32(IKATTN_BATCH_ENV, 0u))
        a->flags |= FT_TT_OP_IKATTN_FLAG_BATCH;
    if (pn_tt_env_u32(IKATTN_ONCE_ENV, 0u)) {
        a->flags |= FT_TT_OP_IKATTN_FLAG_ONCE;
        a->reds |= pn_tt_red("ikattn_once_sink") ? FT_TT_OP_IKATTN_RED_ONCE : 0u;
    }
}

/* Member g on its core: the program, the circular buffers, started. */
static int ikattn_arm_member(pn_tt_ikattn *a, uint32_t g) {
    ft_tt_op_ikattn_residency residency;
    ft_tt_launch_cb_entry placed[FT_TT_OP_IKATTN_CB_COUNT];
    pn_tt_residency *m = &a->member[g];

    residency.q_rows = a->plan[g].q_rows;
    residency.dim_tiles = a->dim_tiles;
    residency.block_tiles = a->block_tiles;
    residency.tile_bytes = PN_TT_TILE_BF16;
    if (!pn_tt_prepare_family_on_core(a->device, m, a->pre ? IKATTN_PRE_PROGRAM : IKATTN_PROGRAM, "ikattn",
                                      IKATTN_CORES_ENV, a->core[g], PN_TT_ONCARD_TRIAD_MASK))
        return -1;
    if (ft_tt_op_ikattn_place_cbs(&residency, placed, m->cb_buffer, sizeof(m->cb_buffer), &m->cb_mask) != FT_TT_OK) {
        fprintf(stderr, "pn_tt: the ikattn circular buffers do not fit at block_tiles %u (%zu B)\n", a->block_tiles,
                ft_tt_op_ikattn_l1_bytes(&residency));
        pn_tt_residency_release(m);
        return -1;
    }
    if (a->pre) { /* ikattn_pre's sync words zero before the boot: L1 outlives a process (foundry ft_tt_op_ikattn.h) */
        const uint32_t zero[FT_TT_OP_IKATTN_PRE_SYNC_BYTES / 4u] = {0u};
        const uint32_t sync = ft_tt_op_ikattn_pre_sync_address(placed);

        if (!sync || a->device->runtime.noc.write(a->device->runtime.noc.user, m->core_x, m->core_y, sync, zero,
                                                  sizeof(zero)) != FT_TT_OK) {
            fprintf(stderr, "pn_tt: ikattn_pre's sync words on core %u could not be cleared\n", a->core[g]);
            pn_tt_residency_release(m);
            return -1;
        }
    }
    return pn_tt_start_family(m) ? 0 : -1;
}

uint32_t pn_tt_ikattn_member_role(uint32_t split, uint32_t part, int roles) {
    static const uint32_t by_part[3] = {FT_TT_OP_IKATTN_ROLE_K, FT_TT_OP_IKATTN_ROLE_Q, FT_TT_OP_IKATTN_ROLE_V};

    if (!roles || split != 3u || part >= 3u)
        return FT_TT_OP_IKATTN_ROLE_ALL;
    /* RED PROOF `ikattn_roles_nov`: part 2 a second Q member (the group's V row never written) */
    if (part == 2u && pn_tt_red("ikattn_roles_nov"))
        return FT_TT_OP_IKATTN_ROLE_Q;
    return by_part[part];
}

int pn_tt_ikattn_member_plan(uint32_t q_rows, uint32_t kv_heads, uint32_t split, uint32_t m, pn_tt_ikattn_member *out) {
    uint32_t g, part, lo, hi;

    if (!out || !q_rows || !kv_heads || !split || split > q_rows || m >= kv_heads * split)
        return -1;
    g = m % kv_heads, part = m / kv_heads;
    lo = part * q_rows / split, hi = (part + 1u) * q_rows / split;
    /* RED PROOF `ikattn_split_heads`: every part takes its group's first heads (the group's last head unserved) */
    if (pn_tt_red("ikattn_split_heads"))
        lo = 0u, hi = q_rows / split;
    out->group = g;
    out->q_first = g * q_rows + lo;
    out->q_rows = hi - lo;
    /* RED PROOF `ikattn_ring_shared`: a group's members share one history ring (a member's write of this position's
     * row can land before another member has read the row it replaces) */
    out->ring = pn_tt_red("ikattn_ring_shared") ? g : m;
    out->role = FT_TT_OP_IKATTN_ROLE_ALL;
    return 0;
}

static int ikattn_arm_members(pn_tt_ikattn *a) {
    const char *env = getenv(IKATTN_CORES_ENV);
    int n = pn_tt_core_list_parse(env && *env ? env : a->split > 1u ? IKATTN_CORES_SPLIT_DEFAULT : IKATTN_CORES_DEFAULT,
                                  a->core, IKATTN_MAX_GROUPS, 139u);

    if (n < (int)a->members) {
        fprintf(stderr, "pn_tt: ikattn needs %u cores, %s names %d\n", a->members, IKATTN_CORES_ENV, n);
        return -1;
    }
    for (uint32_t m = 0; m < a->members; m++)
        if (ikattn_arm_member(a, m) != 0)
            return -1;
    return 0;
}

/* Right before member g's descriptor: if it idle-retired (or is not running), it is released and armed again on its
 * core, and counts as just armed (no idle retire before its first completion), so a serve that sat between requests
 * past the idle limit keeps its attention (the MoE members' rule, pn_tt_moe moe_rearm). */
static int ikattn_member_ready(pn_tt_ikattn *a, uint32_t g) {
    pn_tt_residency *m = &a->member[g];

    if (pn_tt_residency_enqueue_ready(m))
        return 0;
    pn_tt_residency_release(m);
    if (ikattn_arm_member(a, g) != 0) {
        fprintf(stderr, "pn_tt: ikattn: member %u (core %u) did not re-arm\n", g, a->core[g]);
        return -1;
    }
    m->last_alive_seconds = 0.0;
    a->rearms++;
    return 0;
}

pn_tt_ikattn *pn_tt_ikattn_arm(pn_tt_device *device, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                               uint32_t ctx, uint32_t slots, const pn_tt_ikattn_layer *layers, uint32_t layer_count,
                               int pre) {
    const char *program = pre ? IKATTN_PRE_PROGRAM : IKATTN_PROGRAM;
    pn_tt_ikattn *a;
    uint32_t window;

    if (!device || !kv_heads || q_heads % kv_heads || kv_heads > IKATTN_MAX_GROUPS || head_dim % PN_TT_TILE_DIM ||
        !ctx || !slots || layer_count > IKATTN_MAX_LAYERS || !pn_tt_program_is_present(program)) {
        fprintf(stderr, "pn_tt: ikattn refused (shape, or no `%s` program in this build)\n", program);
        return NULL;
    }
    a = calloc(1, sizeof(*a));
    if (!a)
        return NULL;
    a->device = device;
    a->q_heads = q_heads, a->kv_heads = kv_heads, a->head_dim = head_dim;
    a->q_rows = q_heads / kv_heads, a->dim_tiles = head_dim / PN_TT_TILE_DIM;
    a->split = pn_tt_env_u32(IKATTN_SPLIT_ENV, 1u), a->members = kv_heads * a->split;
    if (!a->split || a->split > a->q_rows || a->members > IKATTN_MAX_GROUPS) {
        fprintf(stderr, "pn_tt: ikattn: %s=%u refused (1..%u, at most %u members)\n", IKATTN_SPLIT_ENV, a->split,
                a->q_rows, IKATTN_MAX_GROUPS);
        goto fail;
    }
    a->roles = pre && pn_tt_env_u32(IKATTN_ROLES_ENV, 0u) && a->split == 3u;
    if (pn_tt_env_u32(IKATTN_ROLES_ENV, 0u) && !a->roles)
        fprintf(stderr, "pn_tt: ikattn: %s needs the pre arm at %s=3: off\n", IKATTN_ROLES_ENV, IKATTN_SPLIT_ENV);
    for (uint32_t m = 0; m < a->members; m++) {
        (void)pn_tt_ikattn_member_plan(a->q_rows, kv_heads, a->split, m, &a->plan[m]);
        a->plan[m].role = pn_tt_ikattn_member_role(a->split, m / kv_heads, a->roles);
    }
    a->block_tiles = pn_tt_env_u32(IKATTN_BLOCK_ENV, 4u); /* the three-piece CBs fit 7 at Inkling's shape */
    ikattn_flags(a);
    a->slots = slots, a->layers = layer_count, a->pre = pre;
    /* room for the padded read window past the live end, from any window start */
    window = 2u * a->block_tiles * PN_TT_TILE_DIM;
    if (!a->block_tiles ||
        ft_tt_op_ikattn_kv_layout_init(kv_heads, head_dim, ((ctx + window - 1u) / window + 1u) * window, &a->layout) !=
            FT_TT_OK)
        goto fail;
    a->slot = calloc(slots, sizeof(*a->slot));
    a->row = calloc((size_t)FT_TT_OP_IKATTN_PIECES * kv_heads * head_dim, sizeof(*a->row)); /* pieces 0, 1, 2 */
    if (!a->slot || !a->row)
        goto fail;
    for (uint32_t s = 0; s < slots; s++)
        if (pn_tt_dram_alloc_any(device, (size_t)a->layout.region_bytes, &a->slot[s].k) != 0 ||
            pn_tt_dram_alloc_any(device, (size_t)a->layout.region_bytes, &a->slot[s].v) != 0 ||
            (pre && pn_tt_dram_alloc_any(device, (size_t)a->members * 6u * head_dim * 4u, &a->slot[s].hist) != 0) ||
            /* ZEROED: the padded read window covers tiles past the live end, and a NaN pattern there survives the
             * mask (NaN + -1e30, 0 x NaN). A previous sequence's rows are finite; never-written DRAM need not be. */
            pn_tt_zero_dram(device, a->slot[s].k.logical_bank, (uint32_t)a->slot[s].k.address,
                            (size_t)a->layout.region_bytes) != 0 ||
            pn_tt_zero_dram(device, a->slot[s].v.logical_bank, (uint32_t)a->slot[s].v.address,
                            (size_t)a->layout.region_bytes) != 0) {
            fprintf(stderr, "pn_tt: ikattn: the KV caches do not fit (%u slots x %u positions)\n", slots,
                    a->layout.capacity_positions);
            goto fail;
        }
    for (uint32_t il = 0; il < layer_count; il++)
        if (ikattn_place_layer(a, il, &layers[il]) != 0) {
            fprintf(stderr, "pn_tt: ikattn: layer %u's bias table did not place\n", il);
            goto fail;
        }
    if (ikattn_arm_members(a) != 0)
        goto fail;
    fprintf(stderr, "pn_tt: ikattn on the card — %u groups of %u on %u members, head_dim %u, block_tiles %u, %u caches "
                    "of %u positions (%.1f MiB), %u bias tables%s, flags 0x%x\n",
            kv_heads, a->q_rows, a->members, head_dim, a->block_tiles, slots, a->layout.capacity_positions,
            2.0 * (double)slots * (double)a->layout.region_bytes / (1024.0 * 1024.0), layer_count,
            pre ? ", the pre-ops in the reader (ikattn_pre)" : "", a->flags);
    return a;
fail:
    pn_tt_ikattn_release(a);
    return NULL;
}

void pn_tt_ikattn_split3(float x, float p[3]) {
    uint16_t w[FT_TT_OP_IKATTN_PIECES];

    ft_tt_op_ikattn_split3(x, w);
    for (uint32_t q = 0; q < FT_TT_OP_IKATTN_PIECES; q++)
        p[q] = ft_float_from_bf16(w[q]);
}

int pn_tt_ikattn_append(pn_tt_ikattn *a, uint32_t slot, uint32_t pos, const float *k, const float *v) {
    const double t0 = ik_now();
    size_t n;

    if (!a || slot >= a->slots || pos >= a->layout.capacity_positions ||
        (a->pending && pn_tt_ikattn_settle(a, 0) != 0))
        return -1;
    n = (size_t)a->kv_heads * a->head_dim;
    for (int which = 0; which < 2; which++) {
        const ft_tt_buffer *region = which ? &a->slot[slot].v : &a->slot[slot].k;
        const float *x = which ? v : k;

        for (size_t i = 0; i < n; i++) {
            uint16_t w[FT_TT_OP_IKATTN_PIECES];

            ft_tt_op_ikattn_split3(x[i], w);
            for (uint32_t q = 0; q < FT_TT_OP_IKATTN_PIECES; q++)
                a->row[q * n + i] = w[q];
        }
        for (uint32_t q = 0; q < FT_TT_OP_IKATTN_PIECES; q++)
            for (uint32_t g = 0; g < a->kv_heads; g++)
                for (uint32_t d = 0; d < a->dim_tiles; d++) {
                    const uint64_t tile = region->address + ft_tt_op_ikattn_kv_tile_offset(&a->layout, g, pos, d, q);
                    const uint16_t *src = a->row + q * n + (size_t)g * a->head_dim + (size_t)d * PN_TT_TILE_DIM;

                    /* the position's row: 16 values in face column half 0, 16 in half 1 */
                    for (uint32_t half = 0; half < 2u; half++)
                        if (pn_tt_write_dram(a->device, region->logical_bank,
                                             (uint32_t)(tile + ft_tt_tile_face_index(ft_tt_op_memory_position_row(pos),
                                                                                     half * 16u) * 2u),
                                             src + half * 16u, 32u) != 0)
                            return -1;
                }
    }
    a->appends++;
    a->append_s += ik_now() - t0;
    return 0;
}

/* The fused gate: the flag in the words, its strip's tile 0 in the extension (the next parameter slot). */
static int ikattn_gate(pn_tt_ikattn *a, pn_tt_residency *member, const pn_tt_activation *gate,
                       ft_tt_op_ikattn_request *r, uint32_t ext[FT_TT_OP_IKATTN_WORDS], int write) {
    ft_tt_op_operand g;

    if (!gate)
        return 0;
    if (gate->tile_count < a->q_heads * a->dim_tiles)
        return -1;
    g = pn_tt_operand(a->device, gate);
    r->gated = 1u;
    if (ft_tt_op_ikattn_gate_extension(&g, ext) != FT_TT_OK)
        return -1;
    return write ? pn_tt_residency_write_param_extension(member, 1u, ext) : 0;
}

int pn_tt_ikattn_run(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos, const pn_tt_activation *query,
                     const pn_tt_activation *aux, const pn_tt_activation *gate, const pn_tt_activation *output) {
    const uint32_t group_tiles = a ? a->q_rows * a->dim_tiles : 0u;
    const double t0 = ik_now();
    const ikattn_layer *L;
    uint32_t first_tile = 0u, words[FT_TT_OP_IKATTN_WORDS], ext[FT_TT_OP_IKATTN_WORDS];

    if (!a || slot >= a->slots || layer >= a->layers || pos >= a->layout.capacity_positions || !query || !aux ||
        !output || aux->bank != query->bank ||
        query->tile_count < FT_TT_OP_IKATTN_PIECES * a->kv_heads * group_tiles ||
        output->tile_count < a->kv_heads * group_tiles)
        return -1;
    if ((a->pending && pn_tt_ikattn_settle(a, 0) != 0) || pn_tt_matvec_flush(a->device) != 0)
        return -1;
    L = &a->layer[layer];
    if (L->window && pos + 1u > L->window)
        first_tile = (pos + 1u - L->window) / PN_TT_TILE_DIM;
    for (uint32_t m = 0; m < a->members; m++) {
        const pn_tt_ikattn_member *P = &a->plan[m];
        const uint32_t g = P->group;
        ft_tt_op_ikattn_request r;

        memset(&r, 0, sizeof(r));
        r.q_rows = P->q_rows;
        r.q_first = P->q_first;
        r.dim_tiles = a->dim_tiles;
        r.block_tiles = a->block_tiles;
        r.kv_positions = pos + 1u - first_tile * PN_TT_TILE_DIM;
        r.capacity_tiles = a->layout.capacity_tiles - first_tile;
        r.query_row = 0u;
        r.bias_row0 = ft_tt_op_ikattn_bias_row0(L->d_at_row0, pos, first_tile * PN_TT_TILE_DIM);
        r.query = pn_tt_operand(a->device, query);
        r.query.address += P->q_first * FT_TT_OP_IKATTN_PIECES * a->dim_tiles * PN_TT_TILE_BF16; /* pieces 0, 1, 2 */
        r.aux_address = aux->address;
        for (int which = 0; which < 2; which++) {
            const ft_tt_buffer *region = which ? &a->slot[slot].v : &a->slot[slot].k;
            ft_tt_op_operand *o = which ? &r.values : &r.keys;

            o->x = (uint16_t)a->device->dram[region->logical_bank].x;
            o->y = (uint16_t)a->device->dram[region->logical_bank].y;
            /* RED PROOF `ikattn_group`: every group reads KV head 0's cache (both live, same size: only which
             * head each group attends to changes) */
            o->address = (uint32_t)(region->address +
                                    ft_tt_kv_cache_tile_offset(&a->layout, pn_tt_red("ikattn_group") ? 0u : g,
                                                               first_tile * PN_TT_TILE_DIM, 0u));
            o->tile_bytes = PN_TT_TILE_BF16;
        }
        r.constants.x = (uint16_t)a->device->dram[L->bank].x;
        r.constants.y = (uint16_t)a->device->dram[L->bank].y;
        r.constants.address = L->address;
        r.constants.tile_bytes = PN_TT_TILE_BF16;
        r.output = pn_tt_operand(a->device, output);
        r.output.address += P->q_first * a->dim_tiles * PN_TT_TILE_BF16;
        r.flags = a->flags, r.reds = a->reds;
        memset(ext, 0, sizeof(ext));
        if (ikattn_member_ready(a, m) != 0 || ikattn_gate(a, &a->member[m], gate, &r, ext, 1) != 0 ||
            ft_tt_op_ikattn_parameters(&r, words) != FT_TT_OK ||
            pn_tt_residency_enqueue(&a->member[m], FT_TT_QUEUE_OP_ATTENTION, words, 1u) != 0) {
            fprintf(stderr, "pn_tt: ikattn: member %u (group %u) at position %u did not issue\n", m, g, pos);
            return -1;
        }
    }
    for (uint32_t m = 0; m < a->members; m++)
        if (pn_tt_residency_await(&a->member[m], PN_TT_OP_TIMEOUT_MS) != 0) {
            fprintf(stderr, "pn_tt: ikattn: member %u at position %u did not complete\n", m, pos);
            return -1;
        }
    a->runs++;
    a->run_s += ik_now() - t0;
    return 0;
}

/* Member m's roles block (foundry ft_tt_op_ikattn_roles_extension) in its second parameter extension, the roles flag
 * (and its red) on its request: its role, this run's ticket (the runs so far + 1: nonzero, rising, the same for the
 * group's three members) and the queue coordinates of its group's K (part 0), Q (part 1) and V (part 2) members.
 * RED PROOF `ikattn_roles_krow`: the K member does not write its K row. */
static int ikattn_roles(pn_tt_ikattn *a, uint32_t m, ft_tt_op_ikattn_request *r) {
    const uint32_t g = a->plan[m].group, kv = a->kv_heads;
    const ft_tt_queue *k = &a->member[g].queue, *q = &a->member[kv + g].queue, *v = &a->member[2u * kv + g].queue;
    ft_tt_op_ikattn_roles roles;
    uint32_t words[FT_TT_OP_IKATTN_WORDS];

    memset(&roles, 0, sizeof(roles));
    roles.role = a->plan[m].role;
    roles.ticket = (uint32_t)(a->runs + 1u);
    roles.k_x = k->x, roles.k_y = k->y, roles.v_x = v->x, roles.v_y = v->y, roles.q_x = q->x, roles.q_y = q->y;
    r->flags |= FT_TT_OP_IKATTN_FLAG_ROLES;
    r->reds |= pn_tt_red("ikattn_roles_krow") ? FT_TT_OP_IKATTN_RED_ROLES : 0u;
    if (ft_tt_op_ikattn_roles_extension(&roles, words) != FT_TT_OK)
        return -1;
    return pn_tt_residency_write_param_extension(&a->member[m], 2u, words);
}

/* One PRE run's descriptors, a KV-head member each. `producer` NULL: the projections flushed first, every member
 * awaited. Otherwise each member's descriptor waits on the card for `producer` (the dense chain's proof), member 0
 * joins the others (a NOP gated on each), and nothing is awaited: a->pending until pn_tt_ikattn_settle. */
static int ikattn_pre_issue(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos, const pn_tt_activation *raw,
                            const pn_tt_ikattn_raw *layout, int global, float tau, const pn_tt_activation *gate,
                            const pn_tt_activation *output, const ft_tt_queue *producer) {
    const uint32_t group_tiles = a ? a->q_rows * a->dim_tiles : 0u;
    const double t0 = ik_now();
    const ikattn_layer *L;
    uint32_t first_tile = 0u, words[FT_TT_OP_IKATTN_WORDS], ext[FT_TT_OP_IKATTN_WORDS];

    if (!a || !a->pre || slot >= a->slots || layer >= a->layers || pos >= a->layout.capacity_positions || !raw ||
        !layout || !output || output->tile_count < a->kv_heads * group_tiles)
        return -1;
    if (a->pending && pn_tt_ikattn_settle(a, 0) != 0)
        return -1;
    if (!producer && pn_tt_matvec_flush(a->device) != 0)
        return -1;
    /* the roles: every member ready (re-armed, its sync words zeroed) before any descriptor goes out, so no member's
     * ticket lands in a member that is then re-armed */
    for (uint32_t m = 0; a->roles && m < a->members; m++)
        if (ikattn_member_ready(a, m) != 0)
            return -1;
    L = &a->layer[layer];
    if (L->window && pos + 1u > L->window)
        first_tile = (pos + 1u - L->window) / PN_TT_TILE_DIM;
    for (uint32_t m = 0; m < a->members; m++) {
        const pn_tt_ikattn_member *P = &a->plan[m];
        const uint32_t g = P->group;
        ft_tt_op_ikattn_request r;
        ft_tt_op_ikattn_pre p;
        const ft_tt_buffer *hist = &a->slot[slot].hist;

        memset(&r, 0, sizeof(r));
        r.q_rows = P->q_rows;
        r.q_first = P->q_first;
        r.dim_tiles = a->dim_tiles;
        r.block_tiles = a->block_tiles;
        r.kv_positions = pos + 1u - first_tile * PN_TT_TILE_DIM;
        r.capacity_tiles = a->layout.capacity_tiles - first_tile;
        r.query_row = 0u;
        r.bias_row0 = ft_tt_op_ikattn_bias_row0(L->d_at_row0, pos, first_tile * PN_TT_TILE_DIM);
        r.query = pn_tt_operand(a->device, raw); /* the raw strip's tile 0 */
        r.aux_address = raw->address;            /* unused in PRE mode */
        for (int which = 0; which < 2; which++) {
            const ft_tt_buffer *region = which ? &a->slot[slot].v : &a->slot[slot].k;
            ft_tt_op_operand *o = which ? &r.values : &r.keys;

            o->x = (uint16_t)a->device->dram[region->logical_bank].x;
            o->y = (uint16_t)a->device->dram[region->logical_bank].y;
            o->address = (uint32_t)(region->address +
                                    ft_tt_kv_cache_tile_offset(&a->layout, pn_tt_red("ikattn_group") ? 0u : g,
                                                               first_tile * PN_TT_TILE_DIM, 0u));
            o->tile_bytes = PN_TT_TILE_BF16;
        }
        r.constants.x = (uint16_t)a->device->dram[L->bank].x;
        r.constants.y = (uint16_t)a->device->dram[L->bank].y;
        r.constants.address = L->address;
        r.constants.tile_bytes = PN_TT_TILE_BF16;
        r.output = pn_tt_operand(a->device, output);
        r.output.address += P->q_first * a->dim_tiles * PN_TT_TILE_BF16;
        r.flags = a->flags, r.reds = a->reds;
        memset(&p, 0, sizeof(p));
        p.k_tile = layout->k, p.v_tile = layout->v, p.r_tile = layout->r, p.sink_tile = layout->sink;
        p.tk_tile = layout->tk, p.tv_tile = layout->tv, p.group = g;
        p.history.x = (uint16_t)a->device->dram[hist->logical_bank].x;
        p.history.y = (uint16_t)a->device->dram[hist->logical_bank].y;
        p.history.address = (uint32_t)hist->address + P->ring * 6u * a->head_dim * 4u; /* the member's own ring */
        p.history.tile_bytes = PN_TT_TILE_BF16;
        p.pre_offset = L->pre_offset;
        p.kd = a->kv_heads * a->head_dim;
        p.qd = a->q_heads * a->head_dim;
        p.tau = tau;
        p.position = pos;
        p.global = (uint32_t)(global != 0);
        if (a->roles && ikattn_roles(a, m, &r) != 0) {
            fprintf(stderr, "pn_tt: ikattn_pre: member %u's roles block did not write\n", m);
            return -1;
        }
        if (ikattn_member_ready(a, m) != 0 || (producer && pn_tt_residency_gate_queue(&a->member[m], producer) != 0) ||
            ft_tt_op_ikattn_pre_extension(&p, ext) != FT_TT_OK ||
            ikattn_gate(a, &a->member[m], gate, &r, ext, 0) != 0 ||
            ft_tt_op_ikattn_parameters(&r, words) != FT_TT_OK ||
            pn_tt_residency_write_param_extension(&a->member[m], 1u, ext) != 0 ||
            pn_tt_residency_enqueue(&a->member[m], FT_TT_QUEUE_OP_ATTENTION, words, 1u) != 0) {
            fprintf(stderr, "pn_tt: ikattn_pre: member %u (group %u) at position %u did not issue\n", m, g, pos);
            return -1;
        }
    }
    if (producer) {
        /* THE JOIN: member 0 runs a NOP gated on each other member, so its count proves all of them. Cached (no
         * parameter write): member 0's attention parameters must stay intact while it waits at its own gate. */
        for (uint32_t g = 1; g < a->members; g++)
            if (pn_tt_residency_gate_queue(&a->member[0], &a->member[g].queue) != 0 ||
                pn_tt_residency_enqueue_cached(&a->member[0], FT_TT_QUEUE_OP_NOP,
                                               a->member[0].queue.control_address, 0u, 0u, 0u, 0u, 0u) != 0) {
                fprintf(stderr, "pn_tt: ikattn_pre: the join on member %u did not issue\n", g);
                return -1;
            }
        a->pending = 1;
        a->runs++;
        a->run_s += ik_now() - t0;
        return 0;
    }
    for (uint32_t m = 0; m < a->members; m++)
        if (pn_tt_residency_await(&a->member[m], PN_TT_OP_TIMEOUT_MS) != 0) {
            fprintf(stderr, "pn_tt: ikattn_pre: member %u at position %u did not complete\n", m, pos);
            return -1;
        }
    a->runs++;
    a->run_s += ik_now() - t0;
    return 0;
}

int pn_tt_ikattn_run_pre(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos, const pn_tt_activation *raw,
                         const pn_tt_ikattn_raw *layout, int global, float tau, const pn_tt_activation *gate,
                         const pn_tt_activation *output) {
    return ikattn_pre_issue(a, slot, layer, pos, raw, layout, global, tau, gate, output, NULL);
}

int pn_tt_ikattn_run_pre_gated(pn_tt_ikattn *a, uint32_t slot, uint32_t layer, uint32_t pos,
                               const pn_tt_activation *raw, const pn_tt_ikattn_raw *layout, int global, float tau,
                               const pn_tt_activation *gate, const pn_tt_activation *output,
                               const ft_tt_queue *producer) {
    return producer ? ikattn_pre_issue(a, slot, layer, pos, raw, layout, global, tau, gate, output, producer) : -1;
}

const ft_tt_queue *pn_tt_ikattn_proof(const pn_tt_ikattn *a) {
    return a && a->pending ? &a->member[0].queue : NULL;
}

int pn_tt_ikattn_settle(pn_tt_ikattn *a, int consumer_ok) {
    if (!a || !a->pending)
        return 0;
    a->pending = 0;
    if (consumer_ok) {
        for (uint32_t g = 0; g < a->members; g++)
            pn_tt_residency_mark_settled(&a->member[g]);
        a->hand_offs++;
        return 0;
    }
    for (uint32_t g = 0; g < a->members; g++)
        if (pn_tt_residency_await(&a->member[g], PN_TT_OP_TIMEOUT_MS) != 0) {
            fprintf(stderr, "pn_tt: ikattn_pre: a gated run's member %u did not complete\n", g);
            return -1;
        }
    return 0;
}

uint64_t pn_tt_ikattn_hand_offs(const pn_tt_ikattn *a) {
    return a ? a->hand_offs : 0u;
}

void pn_tt_ikattn_report(const pn_tt_ikattn *a, double tokens) {
    if (!a || tokens <= 0.0)
        return;
    fprintf(stderr, "pn_tt: ikattn — %llu visits, %.4f s/token attention (issue + await), %.4f s/token KV append, "
                    "%llu member re-arms\n",
            (unsigned long long)a->runs, a->run_s / tokens, a->append_s / tokens, (unsigned long long)a->rearms);
}

void pn_tt_ikattn_release(pn_tt_ikattn *a) {
    if (!a)
        return;
    for (uint32_t g = 0; g < IKATTN_MAX_GROUPS; g++)
        if (a->member[g].core_booted) {
            pn_tt_residency_stop(&a->member[g]);
            pn_tt_residency_release(&a->member[g]);
        }
    free(a->slot);
    free(a->row);
    free(a);
}

uint32_t pn_tt_ikattn_busy(const pn_tt_ikattn *a, uint32_t (*w)[4], uint32_t max) {
    uint32_t n = 0;

    for (uint32_t g = 0; a && g < a->members && n < max; g++)
        if (pn_tt_queue_busy(a->device, &a->member[g].queue, w[n]) == FT_TT_OK)
            n++;
    return n;
}

#endif /* USE_TT */
