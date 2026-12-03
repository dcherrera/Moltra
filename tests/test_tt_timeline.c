/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_timeline.c — the P7.2 card timeline's host half with NO CARD and NO USE_TT.
 *
 *   1. THE WIRE AGREES: every kTl* constant in foundry's resident_queue_protocol.h is parsed
 *      and compared with pn_tt_timeline_wire.h; the rings fit the free block and do not
 *      overlap each other or the MoE mailbox.
 *   2. THE CODE ROUND-TRIPS: exact below 8192 ticks, within 1/4096 above, NONE and
 *      SATURATED are never values.
 *   3. THE JOIN RECOVERS A TIMELINE IT DID NOT SEE: a simulated card (three cores, skewed
 *      clocks, the kernel's own encoding and hash) is joined back to the true times, the op
 *      instances, the gaps, the unit's busy union and the control verdict.
 *   4. REDS THAT MUST FAIL: a dropped stamp, a misjoined log, a wrong token, a cursor
 *      break, a core without the timeline image, a control of the wrong length, a host
 *      clock that disagrees with the card's — each must raise RED.
 */

#include "../src/accel/tt/pn_tt_timeline_join.h"
#include "../src/accel/tt/pn_tt_timeline_report.h"
#include "../src/accel/tt/pn_tt_timeline_wire.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PN_TEST_FOUNDRY_DIR
#define PN_TEST_FOUNDRY_DIR "../foundry"
#endif

static int g_failed = 0;
static int g_checked = 0;

#define CHECK(cond, msg) do { \
    g_checked++; \
    if (!(cond)) { \
        g_failed++; \
        printf("  FAIL %s\n", (msg)); \
    } \
} while (0)

#define HZ 1.35e9

static bool near(double got, double want, double tolerance)
{
    double d = got - want;

    return (d < 0.0 ? -d : d) <= tolerance;
}

/* ---------------------------------------------------------------- 1. wire */

static char *read_text(const char *relative)
{
    char path[512];
    FILE *f;
    char *text;
    long size;

    snprintf(path, sizeof(path), "%s/tt/%s", PN_TEST_FOUNDRY_DIR, relative);
    f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    size = ftell(f);
    fseek(f, 0, SEEK_SET);
    text = calloc((size_t)size + 1u, 1u);
    if (text && fread(text, 1u, (size_t)size, f) != (size_t)size) {
        free(text);
        text = NULL;
    }
    fclose(f);
    return text;
}

/** `enum { name = value };` (the wire-contract form), or -1. */
static long kernel_constant(const char *text, const char *name)
{
    char pattern[96];
    const char *at;

    snprintf(pattern, sizeof(pattern), "enum { %s = ", name);
    at = text ? strstr(text, pattern) : NULL;
    return at ? strtol(at + strlen(pattern), NULL, 0) : -1;
}

/** `#define name value`, or -1. */
static long define_value(const char *text, const char *name)
{
    char pattern[96];
    const char *at;

    snprintf(pattern, sizeof(pattern), "#define %s ", name);
    at = text ? strstr(text, pattern) : NULL;
    return at ? strtol(at + strlen(pattern), NULL, 0) : -1;
}

typedef struct { long begin, end; const char *owner; } span;

/** Every range of the queue region the timeline must NOT touch, from foundry's own headers,
 *  at ring depth `capacity`. Returns the count; -1 if a constant is missing. */
static int forbidden_spans(uint32_t capacity, span *out)
{
    char *queue = read_text("kernels/resident_queue_protocol.h");
    char *pre = read_text("kernels/resident_precondition_protocol.h");
    char *pull = read_text("kernels/resident_group_pull.h");
    char *host = read_text("ft_tt_queue.h");
    char *moe = read_text("kernels/resident_matmul_moe_protocol.h");
    const long sidecar = kernel_constant(pre, "kPreSidecarOffset");
    const long pre_end = kernel_constant(pre, "kPreRegionEnd");
    const long table = kernel_constant(queue, "kPullTableOffset");
    const long members = kernel_constant(queue, "kPullMaxMembers");
    const long scratch = kernel_constant(queue, "kPullScratchOffset");
    const long sweep = kernel_constant(pull, "kGroupPullSweepOffset");
    const long overflow = define_value(host, "FT_TT_QUEUE_PARAM_CACHE_OVERFLOW_OFFSET");
    const long group = define_value(host, "FT_TT_QUEUE_GROUP_OFFSET");
    const long group_max = define_value(host, "FT_TT_QUEUE_GROUP_MAX_MEMBERS");
    const long mailbox = define_value(moe, "FT_TT_MOE_MAILBOX_OFFSET");
    const long mailbox_bytes = define_value(moe, "FT_TT_MOE_MAILBOX_BYTES");
    int n = -1;

    if (sidecar >= 0 && pre_end > 0 && table > 0 && members > 0 && scratch > 0 && sweep > 0 &&
        overflow > 0 && group > 0 && group_max > 0 && mailbox > 0 && mailbox_bytes > 0) {
        n = 0;
        out[n++] = (span){ 0x0, 0x100, "control + status" };
        out[n++] = (span){ 0x100, 0x100 + 32L * (long)capacity, "the ring" };
        out[n++] = (span){ sidecar, pre_end, "S2 sidecar + reader words" };
        out[n++] = (span){ mailbox, mailbox + mailbox_bytes, "MoE mailbox" };
        out[n++] = (span){ overflow, group, "parameter cache + rotating slots" };
        out[n++] = (span){ group, group + 4L * (16 + 2 * group_max), "group block (max members)" };
        out[n++] = (span){ table, table + 4L * (2 + members), "pull table" };
        out[n++] = (span){ sweep, 0xFEF0, "pull sweep" };
        out[n++] = (span){ scratch, scratch + 16, "pull scratch" };
    }
    free(queue);
    free(pre);
    free(pull);
    free(host);
    free(moe);
    return n;
}

static bool overlaps(long b0, long e0, long b1, long e1)
{
    return b0 < e1 && b1 < e0;
}

/** The timeline's ranges at depth `capacity` (the tail, the segments, the header block)
 *  against every forbidden range and each other. */
static bool layout_is_free(uint32_t capacity, char *why, size_t why_size)
{
    span bad[16], ours[8];
    int nb = forbidden_spans(capacity, bad), no = 0, i, j;
    uint32_t k;

    if (nb < 0) {
        snprintf(why, why_size, "a foundry layout constant is missing");
        return false;
    }
    if (pn_tt_tl_tail_bytes(capacity))
        ours[no++] = (span){ (long)(PN_TT_TL_TAIL_END - pn_tt_tl_tail_bytes(capacity)),
                             PN_TT_TL_TAIL_END, "tail" };
    for (k = 0; k < PN_TT_TL_SEGMENTS; k++)
        ours[no++] = (span){ (long)pn_tt_tl_segment[k][0], (long)pn_tt_tl_segment[k][1], "seg" };
    ours[no++] = (span){ PN_TT_TL_BLOCK_OFFSET,
                         PN_TT_TL_HEADER_OFFSET + 2L * PN_TT_TL_HEADER_BYTES, "headers" };
    for (i = 0; i < no; i++) {
        if (ours[i].begin < 0 || ours[i].end > 0x10000 || ours[i].begin % 16 || ours[i].end % 16) {
            snprintf(why, why_size, "%s 0x%lx..0x%lx is off the region or a 16-byte line",
                     ours[i].owner, ours[i].begin, ours[i].end);
            return false;
        }
        for (j = 0; j < nb; j++)
            if (overlaps(ours[i].begin, ours[i].end, bad[j].begin, bad[j].end)) {
                snprintf(why, why_size, "%s 0x%lx..0x%lx overlaps %s 0x%lx..0x%lx at %u slots",
                         ours[i].owner, ours[i].begin, ours[i].end, bad[j].owner,
                         bad[j].begin, bad[j].end, (unsigned)capacity);
                return false;
            }
        for (j = i + 1; j < no; j++)
            if (overlaps(ours[i].begin, ours[i].end, ours[j].begin, ours[j].end)) {
                snprintf(why, why_size, "%s overlaps %s", ours[i].owner, ours[j].owner);
                return false;
            }
    }
    return true;
}

static void test_wire(void)
{
    char *text = read_text("kernels/resident_queue_protocol.h");
    static const char *const seg_name[PN_TT_TL_SEGMENTS][2] = {
        { "kTlSeg1", "kTlSeg1End" }, { "kTlSeg2", "kTlSeg2End" }, { "kTlSeg3", "kTlSeg3End" },
        { "kTlSeg4", "kTlSeg4End" }, { "kTlSeg5", "kTlSeg5End" }
    };
    static const struct { const char *name; long want; } table[] = {
        { "kTlBlockOffset", PN_TT_TL_BLOCK_OFFSET },
        { "kTlHeaderOffset", PN_TT_TL_HEADER_OFFSET },
        { "kTlHeaderBytes", PN_TT_TL_HEADER_BYTES },
        { "kTlTailOffset", PN_TT_TL_TAIL_OFFSET },
        { "kTlTailEnd", PN_TT_TL_TAIL_END },
        { "kTlAnchorTicks", PN_TT_TL_ANCHOR_TICKS },
        { "kTlMarker", PN_TT_TL_MARKER },
        { "kTlMagic", PN_TT_TL_MAGIC },
        { "kTlCodeNone", PN_TT_TL_CODE_NONE },
        { "kTlCodeSaturated", PN_TT_TL_CODE_SATURATED },
        { "kTlHdrMagic", PN_TT_TL_HDR_MAGIC },
        { "kTlHdrGen", PN_TT_TL_HDR_GEN },
        { "kTlHdrCount", PN_TT_TL_HDR_COUNT },
        { "kTlHdrFirst", PN_TT_TL_HDR_FIRST },
        { "kTlHdrHash", PN_TT_TL_HDR_HASH },
        { "kTlHdrBreaks", PN_TT_TL_HDR_BREAKS },
        { "kTlHdrOnGen", PN_TT_TL_HDR_ON_GEN },
        { "kTlHdrOnClock", PN_TT_TL_HDR_ON_CLOCK },
        { "kTlHdrOffGen", PN_TT_TL_HDR_OFF_GEN },
        { "kTlHdrOffClock", PN_TT_TL_HDR_OFF_CLOCK },
        { "kTlHdrUsed", PN_TT_TL_HDR_USED },
        { "kTlHdrProcessor", PN_TT_TL_HDR_PROCESSOR },
        { "kTlHdrDelayIndex", PN_TT_TL_HDR_DELAY_INDEX },
        { "kTlHdrDelayPickup", PN_TT_TL_HDR_DELAY_PICKUP },
        { "kTlHdrDelayCodes", PN_TT_TL_HDR_DELAY_CODES },
        { "kTlHdrDelayGen", PN_TT_TL_HDR_DELAY_GEN },
    };
    static const uint32_t depths[4] = { 2u, 8u, 16u, 64u };
    size_t i;
    uint32_t k;

    printf("wire: host mirror vs %s/tt/kernels/resident_queue_protocol.h\n", PN_TEST_FOUNDRY_DIR);
    CHECK(text != NULL, "the kernel header reads");
    if (!text)
        return;
    for (i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
        char msg[128];

        snprintf(msg, sizeof(msg), "%s = %ld on the card and on the host", table[i].name,
                 table[i].want);
        CHECK(kernel_constant(text, table[i].name) == table[i].want, msg);
    }
    for (k = 0; k < PN_TT_TL_SEGMENTS; k++) {
        char msg[128];

        snprintf(msg, sizeof(msg), "segment %u [0x%x, 0x%x) on the card and on the host",
                 (unsigned)k + 1u, (unsigned)pn_tt_tl_segment[k][0],
                 (unsigned)pn_tt_tl_segment[k][1]);
        CHECK(kernel_constant(text, seg_name[k][0]) == (long)pn_tt_tl_segment[k][0] &&
                  kernel_constant(text, seg_name[k][1]) == (long)pn_tt_tl_segment[k][1], msg);
    }
    free(text);
    /* THE PROOF: free with S2 (0x900..0xE20) at every ring depth, and of every other user of
     * the queue region, all read out of foundry's own headers. */
    for (k = 0; k < 4u; k++) {
        char why[256] = "", msg[300];

        snprintf(msg, sizeof(msg), "free at %u ring slots with S2 on: %s", (unsigned)depths[k],
                 why);
        if (!layout_is_free(depths[k], why, sizeof(why)))
            snprintf(msg, sizeof(msg), "free at %u ring slots with S2 on: %s",
                     (unsigned)depths[k], why);
        CHECK(why[0] == '\0', msg);
    }
    {
        bool aligned = true;

        for (k = 0; k < 4u; k++) {
            uint32_t b0, e0, b1, e1, run = 0u;

            pn_tt_tl_span(depths[k], PN_TT_TL_BRISC, &b0, &e0);
            pn_tt_tl_span(depths[k], PN_TT_TL_NCRISC, &b1, &e1);
            aligned = aligned && b0 == 0u && e0 == b1 &&
                      pn_tt_tl_stream_offset(depths[k], b1, &run) % 16u == 0u &&
                      e1 == pn_tt_tl_stream_bytes(depths[k]);
        }
        CHECK(aligned, "BRISC | NCRISC split on a 16-byte line at 2/8/16/64 slots");
    }
    for (k = 0; k < 2u; k++) {
        uint32_t b, e, b64, e64;
        char msg[128];

        pn_tt_tl_span(8u, k, &b, &e);
        pn_tt_tl_span(64u, k, &b64, &e64);
        snprintf(msg, sizeof(msg), "%s holds %u records at 8 slots (>= 525, run 3's busiest "
                 "core with the control), %u at 64", k ? "NCRISC" : "BRISC",
                 (unsigned)((e - b) / 6u), (unsigned)((e64 - b64) / 6u));
        CHECK((e - b) / 6u >= 560u, msg);
        printf("  %s\n", msg);
    }
}

/* ---------------------------------------------------------------- 2. code */

static void test_code(void)
{
    uint32_t t, out = 0u;
    bool exact = true, close = true;

    printf("code: the 16-bit log code\n");
    for (t = 0; t < 8192u; t++)
        exact = exact && pn_tt_tl_decode(pn_tt_tl_encode(t), &out) && out == t;
    CHECK(exact, "every tick count below 8192 round-trips exactly");
    for (t = 8192u; t < 130000000u; t = t + t / 7u + 13u) {
        uint32_t code = pn_tt_tl_encode(t);

        close = close && pn_tt_tl_decode(code, &out) && out <= t &&
                (double)(t - out) <= (double)t / 4096.0;
    }
    CHECK(close, "above 8192 the decode is within 1/4096 below the truth, to 130M ticks");
    CHECK(pn_tt_tl_encode(0xFFFFFFFFu) == PN_TT_TL_CODE_SATURATED, "4 G ticks saturates");
    CHECK(!pn_tt_tl_decode(PN_TT_TL_CODE_NONE, &out), "NONE is not a value");
    CHECK(!pn_tt_tl_decode(PN_TT_TL_CODE_SATURATED, &out), "SATURATED is not a value");
    /* the kernel's hash: hash = rotl5(hash) ^ token, from 0 — known answers, order matters */
    CHECK(pn_tt_tl_hash_step(pn_tt_tl_hash_step(0u, 1u), 2u) == 34u, "hash(1, 2) = 34");
    CHECK(pn_tt_tl_hash_step(0x80000000u, 0u) == 0x10u, "hash rotates (bit 31 -> bit 4)");
    CHECK(pn_tt_tl_hash_step(pn_tt_tl_hash_step(0u, 1u), 2u) !=
              pn_tt_tl_hash_step(pn_tt_tl_hash_step(0u, 2u), 1u), "hash is order-sensitive");
    {
        bool never = true;

        for (t = 0; t < 140000000u; t += 997u)
            never = never && pn_tt_tl_encode(t) != PN_TT_TL_CODE_NONE;
        CHECK(never, "the encoder never emits NONE");
    }
}

static void test_stream(void)
{
    static uint16_t hw[4096];
    static uint32_t rec[1100][2];
    static uint32_t truth[1100][3];
    pn_tt_tl_stream_writer w = { hw, 4096u, 0u, false, false, 0u };
    uint32_t t = 0xFFFF0000u, k, n, ticks = 0u;
    bool bad = true, ok = true, anchors_ok, fits = true;

    printf("stream: the compact record stream\n");
    /* busy gaps, long gaps (anchor), a saturated end (the next anchors), a 32-bit wrap */
    for (k = 0; k < 1000u; k++) {
        const uint32_t gap = k % 97u == 0u ? 3000000u : (k * 2654435761u) % 40000u;
        const uint32_t first = (k * 7919u) % 30000u;
        const uint32_t end = k == 500u ? 0xF0000000u : first + (k * 104729u) % 400000u;

        t += gap;
        truth[k][0] = t;
        truth[k][1] = pn_tt_tl_encode(first);
        truth[k][2] = pn_tt_tl_encode(end);
        fits = pn_tt_tl_stream_append(&w, t, truth[k][1], truth[k][2]) && fits;
        t += end > 4000000u ? 4000000u : end;
    }
    CHECK(fits, "1000 records with anchors fit 4096 halfwords");
    n = pn_tt_tl_stream_decode(hw, w.used, rec, 1100u, &bad);
    CHECK(!bad && n == 1000u, "1000 records decode, cleanly");
    for (k = 0; k < n && k < 1000u; k++) {
        const uint32_t err = truth[k][0] - rec[k][0];

        /* the pickup is never late, and early by at most 1/4096 of the gap (< 2^20 ticks) */
        ok = ok && err <= 256u && rec[k][1] == (truth[k][1] | (truth[k][2] << 16));
    }
    CHECK(ok, "pickups within 256 ticks (0.19 us) and every code exact");
    anchors_ok = hw[0] == PN_TT_TL_MARKER;
    CHECK(anchors_ok, "the window's first record is an anchor");
    CHECK(pn_tt_tl_decode(rec[1][1] >> 16, &ticks), "ends decode");
    /* capacity: 568 plain records fit 8-slot BRISC's half of the S2-free stream, then no more */
    {
        uint32_t b, e;
        pn_tt_tl_stream_writer f;

        pn_tt_tl_span(8u, PN_TT_TL_BRISC, &b, &e);
        memset(&f, 0, sizeof(f));
        f.halfwords = hw;
        f.limit = (e - b) / 2u;
        for (k = 0; pn_tt_tl_stream_append(&f, 1000u + k * 100u, 5u, 50u); k++)
            ;
        CHECK(k >= 560u && f.full, "a busy stream holds >= 560 records at 8 slots, then stops");
        CHECK(!pn_tt_tl_stream_append(&f, 1000u + k * 100u, 5u, 50u), "full stays full");
    }
    /* a malformed stream (a gap record before any anchor) is reported */
    hw[0] = 10u;
    hw[1] = 1u;
    hw[2] = 2u;
    (void)pn_tt_tl_stream_decode(hw, 3u, rec, 1100u, &bad);
    CHECK(bad, "a stream that does not start with an anchor is BAD");
}

/* ---------------------------------------------------------------- 3. a simulated card */

enum { SIM_CORES = 3, SIM_OPS = 5 };

/** True per-descriptor stamps on the GLOBAL clock; first = 0 means "no first event". */
typedef struct {
    uint32_t pick[2], first[2], end[2];
} sim_truth;

typedef struct {
    pn_tt_tl_op ops[SIM_OPS];
    sim_truth truth[SIM_OPS];
    pn_tt_tl_core cores[SIM_CORES];
    uint32_t arm;
} sim_card;

static const uint16_t sim_xy[SIM_CORES][2] = { { 1, 1 }, { 2, 2 }, { 3, 3 } };

static void sim_op(sim_card *s, int i, int core, uint32_t index, uint32_t a5, const char *family,
                   const char *function, int layer, uint32_t a0, const uint32_t t[6])
{
    pn_tt_tl_op *op = &s->ops[i];

    memset(op, 0, sizeof(*op));
    op->x = sim_xy[core][0];
    op->y = sim_xy[core][1];
    op->index = index;
    op->opcode = strcmp(family, "eltwise") == 0 ? 0x09u : (layer < -3 ? 0x06u : 0x08u);
    op->token = 0x9E3779B9u * (index + 1u) ^ (uint32_t)(core * 0x1111u);
    op->a0 = a0;
    op->group_sequence = a5;
    op->layer = layer;
    op->layer_kind = layer >= 0 ? 's' : '-';
    op->unit = 0u;
    op->seq = (uint32_t)i;
    snprintf(op->family, sizeof(op->family), "%s", family);
    snprintf(op->function, sizeof(op->function), "%s", function);
    snprintf(op->phase, sizeof(op->phase), "%s", layer < -3 ? "control" : "verify");
    s->truth[i].pick[0] = t[0];
    s->truth[i].first[0] = t[1];
    s->truth[i].end[0] = t[2];
    s->truth[i].pick[1] = t[3];
    s->truth[i].first[1] = t[4];
    s->truth[i].end[1] = t[5];
}

/** Build the card's L1 the way the kernels write it: per core clock = global + offset; the
 *  arm write lands at global `on[c]`, the host noted it at on[c] / HZ seconds. */
static void sim_build(sim_card *s, const int32_t offset[SIM_CORES], const uint32_t on[SIM_CORES])
{
    int c, i;
    unsigned p;

    s->arm = 0x5EED0001u;
    memset(s->cores, 0, sizeof(s->cores));
    for (c = 0; c < SIM_CORES; c++) {
        pn_tt_tl_core *core = &s->cores[c];

        core->x = sim_xy[c][0];
        core->y = sim_xy[c][1];
        core->read_ok = true;
        core->arm_host_seconds = (double)on[c] / HZ;
        for (p = 0; p < 2u; p++) {
            uint32_t *h = core->header[p];

            h[PN_TT_TL_HDR_MAGIC] = PN_TT_TL_MAGIC;
            h[PN_TT_TL_HDR_GEN] = s->arm;
            h[PN_TT_TL_HDR_ON_GEN] = s->arm;
            h[PN_TT_TL_HDR_ON_CLOCK] = on[c] + (uint32_t)offset[c] + p * 40u;
            h[PN_TT_TL_HDR_PROCESSOR] = p;
            h[PN_TT_TL_HDR_FIRST] = UINT32_MAX;
        }
    }
    for (i = 0; i < SIM_OPS; i++) {
        for (c = 0; c < SIM_CORES; c++)
            if (s->ops[i].x == sim_xy[c][0] && s->ops[i].y == sim_xy[c][1])
                break;
        for (p = 0; p < 2u; p++) {
            uint32_t *h = s->cores[c].header[p];
            uint32_t k = h[PN_TT_TL_HDR_COUNT]++;
            const sim_truth *t = &s->truth[i];
            const uint32_t pick = t->pick[p] + (uint32_t)offset[c];

            if (h[PN_TT_TL_HDR_FIRST] == UINT32_MAX)
                h[PN_TT_TL_HDR_FIRST] = s->ops[i].index;
            h[PN_TT_TL_HDR_HASH] = pn_tt_tl_hash_step(h[PN_TT_TL_HDR_HASH], s->ops[i].token);
            s->cores[c].records[p][k][0] = pick;
            s->cores[c].records[p][k][1] =
                (t->first[p] ? pn_tt_tl_encode(t->first[p] - t->pick[p]) : PN_TT_TL_CODE_NONE) |
                (pn_tt_tl_encode(t->end[p] - t->pick[p]) << 16);
            s->cores[c].recorded[p] = k + 1u;
        }
    }
}

/** The scenario: an eltwise add, a two-member matmul (one group sequence), an eltwise silu,
 *  then the 20 us control on matmul m0. Core 0 = eltwise, 1 = matmul m0, 2 = matmul m1. */
static void sim_scenario(sim_card *s, uint32_t control_ticks)
{
    const uint32_t add[6] = { 1000, 1500, 4000, 1100, 3000, 5000 };
    const uint32_t mm0[6] = { 6000, 6500, 20000, 6050, 18000, 21000 };
    const uint32_t mm1[6] = { 6100, 6600, 19000, 6150, 17000, 22000 };
    const uint32_t silu[6] = { 23000, 23400, 25000, 23100, 24000, 26000 };
    const uint32_t ctl[6] = { 30000, 0, 30000 + control_ticks + 100u, 30050, 0,
                              30000 + control_ticks + 300u };

    sim_op(s, 0, 0, 10, 0, "eltwise", "add", 0, 0xA000u, add);
    sim_op(s, 1, 1, 20, 7, "matmul m0", "k8n4", 0, 0xA040u, mm0);
    sim_op(s, 2, 2, 30, 7, "matmul m1", "k8n4", 0, 0xA040u, mm1);
    sim_op(s, 3, 0, 11, 0, "eltwise", "silu", 0, 0xA080u, silu);
    sim_op(s, 4, 1, 21, 0, "control", "delay", PN_TT_TL_LAYER_CONTROL, control_ticks, ctl);
}

static int sim_join(const sim_card *s, pn_tt_tl_align align, pn_tt_tl_join *join)
{
    pn_tt_tl_join_config config = { s->arm, HZ, align, 2.0, NULL };

    return pn_tt_tl_join_run(s->ops, SIM_OPS, s->cores, SIM_CORES, &config, join);
}

/** Every recovered stamp equals the truth minus the window origin (the first pickup, 1000). */
static bool sim_times_match(const sim_card *s, const pn_tt_tl_join *join)
{
    int i;
    unsigned p;

    for (i = 0; i < SIM_OPS; i++)
        for (p = 0; p < 2u; p++) {
            const pn_tt_tl_stamps *st = &join->rows[i].p[p];
            const sim_truth *t = &s->truth[i];

            if (!st->have || st->pickup != (int64_t)t->pick[p] - 1000)
                return false;
            if (t->first[p] && (!st->first_ok || st->first != (int64_t)t->first[p] - 1000))
                return false;
            if (!t->first[p] && st->first_ok)
                return false;
            /* the end code is exact below 8192 ticks, else within 1/4096 */
            if (!st->end_ok || st->end > (int64_t)t->end[p] - 1000 ||
                (double)((int64_t)t->end[p] - 1000 - st->end) >
                    (double)(t->end[p] - t->pick[p]) / 4096.0)
                return false;
        }
    return true;
}

static void test_join_recovers(void)
{
    static sim_card s;
    const int32_t synced[SIM_CORES] = { 0, 0, 0 };
    const int32_t skewed[SIM_CORES] = { 0, 5000, -3000 };
    const uint32_t on[SIM_CORES] = { 100, 300, 500 };
    pn_tt_tl_join join;

    printf("join: a simulated card, synchronised and skewed clocks\n");
    sim_scenario(&s, 27000u);
    sim_build(&s, synced, on);
    CHECK(sim_join(&s, PN_TT_TL_ALIGN_AUTO, &join) == 0, "join runs (synchronised)");
    CHECK(join.red == 0u, "no RED on a faithful card (synchronised)");
    CHECK(!join.broadcast_aligned, "synchronised clocks keep RAW alignment");
    CHECK(join.skew_max_us < 0.1, "synchronised clocks estimate ~0 skew");
    CHECK(join.anchored_cores == SIM_CORES, "every core anchored on its ON stamp");
    CHECK(sim_times_match(&s, &join), "every stamp recovered (synchronised)");
    CHECK(join.ops_without_record == 0u && join.overflow == 0u, "full coverage");
    pn_tt_tl_join_free(&join);

    sim_build(&s, skewed, on);
    CHECK(sim_join(&s, PN_TT_TL_ALIGN_AUTO, &join) == 0, "join runs (skewed)");
    CHECK(join.red == 0u, "no RED on a faithful card (skewed)");
    CHECK(join.broadcast_aligned, "3.7 us of skew switches AUTO to BROADCAST alignment");
    CHECK(near(join.skew_max_us, 5000.0 / HZ * 1e6, 0.01), "skew estimate = the injected 5000 ticks");
    CHECK(sim_times_match(&s, &join), "every stamp recovered on the global clock (skewed)");
    pn_tt_tl_join_free(&join);

    CHECK(sim_join(&s, PN_TT_TL_ALIGN_RAW, &join) == 0, "join runs (skewed, forced RAW)");
    CHECK(!sim_times_match(&s, &join), "RED: forced RAW alignment on skewed clocks is wrong");
    pn_tt_tl_join_free(&join);
}

static void test_report_math(void)
{
    static sim_card s;
    const int32_t synced[SIM_CORES] = { 0, 0, 0 };
    const uint32_t on[SIM_CORES] = { 100, 300, 500 };
    const double us = 1e6 / HZ;
    pn_tt_tl_join join;
    pn_tt_tl_instance *in = NULL;
    uint32_t *of = NULL;
    pn_tt_tl_intervals iv;
    pn_tt_tl_control control;
    size_t n;

    printf("report: intervals, instances, gaps, stats, control\n");
    sim_scenario(&s, 27000u);
    sim_build(&s, synced, on);
    if (sim_join(&s, PN_TT_TL_ALIGN_AUTO, &join) != 0) {
        CHECK(false, "join runs");
        return;
    }
    iv = pn_tt_tl_intervals_of(&join.rows[0], HZ);
    CHECK(iv.ok[PN_TT_TL_WAKE] && near(iv.us[PN_TT_TL_WAKE], 100 * us, 1e-9), "wake = T5 - T0");
    CHECK(near(iv.us[PN_TT_TL_STARTUP], 500 * us, 1e-9), "startup = T1 - T0");
    CHECK(near(iv.us[PN_TT_TL_INPUT], 2500 * us, 1e-9), "input = T2 - T1");
    CHECK(near(iv.us[PN_TT_TL_FIRST_OUT], 1500 * us, 1e-9), "first_out = T3 - T1");
    CHECK(near(iv.us[PN_TT_TL_TAIL], 1000 * us, 1e-9), "tail = T4 - T2");
    CHECK(near(iv.us[PN_TT_TL_POST], 2000 * us, 1e-9), "post = T4 - T3");
    CHECK(near(iv.us[PN_TT_TL_TOTAL], 4000 * us, 1e-9), "total = max end - min pickup");
    iv = pn_tt_tl_intervals_of(&join.rows[4], HZ);
    CHECK(!iv.ok[PN_TT_TL_STARTUP] && !iv.ok[PN_TT_TL_POST], "no first event -> no startup/post");

    n = pn_tt_tl_instances(s.ops, SIM_OPS, &join, HZ, &in, &of);
    CHECK(n == 4u, "4 op instances: add, the matmul pair (one a5), silu, control");
    if (n == 4u) {
        CHECK(of[1] == of[2] && of[0] != of[1] && of[3] != of[0], "grouping by a5 and function");
        CHECK(near(in[1].start_us, 5000 * us, 1e-9) && near(in[1].end_us, 21000 * us, 1e-9),
              "matmul instance spans its earliest pickup to its latest post");
        CHECK(in[0].has_next && near(in[0].gap_next_us, 1000 * us, 1e-9),
              "gap add -> matmul = 1000 ticks");
        CHECK(in[1].has_next && near(in[1].gap_next_us, 1000 * us, 1e-9),
              "gap matmul -> silu = 1000 ticks");
        CHECK(in[0].occurrence == 1u && in[2].occurrence == 1u, "occurrence counts per name");
    }
    free(in);
    free(of);
    {
        double v[10] = { 5, 1, 9, 3, 7, 2, 8, 4, 10, 6 };
        pn_tt_tl_stats st = pn_tt_tl_stats_of(v, 10);

        CHECK(near(st.mean, 5.5, 1e-12) && st.p50 == 5.0 && st.p90 == 9.0,
              "stats: mean 5.5, p50 5, p90 9 (nearest rank) of 1..10");
        st = pn_tt_tl_stats_of(v, 1);
        CHECK(st.p50 == st.p90 && st.n == 1u, "stats of one value");
    }
    control = pn_tt_tl_control_check(s.ops, SIM_OPS, &join, HZ, 20.5e-6);
    CHECK(control.found && control.card_ok && control.host_ok,
          "the 20 us control reads 20.07 us on the card and agrees with the host");
    control = pn_tt_tl_control_check(s.ops, SIM_OPS, &join, HZ, 0.0);
    CHECK(control.found && !control.host_ok, "RED: a control without a host time");
    {
        FILE *devnull = fopen("/dev/null", "w");
        pn_tt_tl_report_config config = { HZ, 20.5e-6 };

        CHECK(devnull && pn_tt_tl_report_write(s.ops, SIM_OPS, &join, s.cores, &config, devnull,
                                               devnull) == 0, "the report writes");
        if (devnull)
            fclose(devnull);
    }
    pn_tt_tl_join_free(&join);
}

/* ---------------------------------------------------------------- 4. reds */

static uint32_t sim_red(void (*mutate)(sim_card *s))
{
    static sim_card s;
    const int32_t synced[SIM_CORES] = { 0, 0, 0 };
    const uint32_t on[SIM_CORES] = { 100, 300, 500 };
    pn_tt_tl_join join;
    uint32_t red;

    sim_scenario(&s, 27000u);
    sim_build(&s, synced, on);
    mutate(&s);
    if (sim_join(&s, PN_TT_TL_ALIGN_AUTO, &join) != 0)
        return 0u;
    red = join.red;
    pn_tt_tl_join_free(&join);
    return red;
}

static void red_drop_stamp(sim_card *s)
{
    /* the eltwise core's BRISC lost its last descriptor: count and hash cover one fewer */
    uint32_t *h = s->cores[0].header[PN_TT_TL_BRISC];

    h[PN_TT_TL_HDR_COUNT] = 1u;
    h[PN_TT_TL_HDR_HASH] = pn_tt_tl_hash_step(0u, s->ops[0].token);
}

static void red_misjoin(sim_card *s)
{
    s->ops[0].index = 11u; /* the host's log is one off on the eltwise core */
    s->ops[3].index = 12u;
}

static void red_wrong_token(sim_card *s) { s->ops[2].token ^= 1u; }

static void red_break(sim_card *s) { s->cores[1].header[PN_TT_TL_NCRISC][PN_TT_TL_HDR_BREAKS] = 1u; }

static void red_shipped_image(sim_card *s)
{
    int c;

    for (c = 0; c < SIM_CORES; c++) {
        s->cores[c].header[0][PN_TT_TL_HDR_MAGIC] = 0u;
        s->cores[c].header[1][PN_TT_TL_HDR_MAGIC] = 0u;
    }
}

static void red_bad_stream(sim_card *s) { s->cores[1].stream_bad[PN_TT_TL_NCRISC] = true; }

static void red_matmul_without_image(sim_card *s)
{
    /* card run 3's hole: a matmul member read without magic was "uninstrumented", RED 0 */
    s->cores[2].header[0][PN_TT_TL_HDR_MAGIC] = 0u;
    s->cores[2].header[1][PN_TT_TL_HDR_MAGIC] = 0u;
}

static void red_puller_without_image(sim_card *s)
{
    /* the puller: no timeline build, so no magic by design — listed, NOT red */
    red_matmul_without_image(s);
    snprintf(s->ops[2].family, sizeof(s->ops[2].family), "puller");
}

static void red_header_unread(sim_card *s)
{
    /* a failed header read must not pass for "no image" (nor be listed as uninstrumented) */
    s->cores[2].read_ok = false;
    snprintf(s->ops[2].family, sizeof(s->ops[2].family), "puller");
}

static void red_stale_generation(sim_card *s) { s->cores[0].header[1][PN_TT_TL_HDR_GEN] ^= 2u; }

static void red_unlogged_op(sim_card *s)
{
    /* a descriptor ran in the window that the host never logged (staged before the arm) */
    s->ops[3].x = 9u;
}

static void red_none(sim_card *s) { (void)s; }

static void test_reds(void)
{
    sim_card *s = calloc(1u, sizeof(*s));
    pn_tt_tl_join join;
    pn_tt_tl_control control;
    const int32_t synced[SIM_CORES] = { 0, 0, 0 };
    const uint32_t on[SIM_CORES] = { 100, 300, 500 };

    printf("reds: every one must raise RED\n");
    CHECK(sim_red(red_none) == 0u, "control arm: the faithful card is green");
    CHECK(sim_red(red_drop_stamp) > 0u, "RED: one dropped stamp");
    CHECK(sim_red(red_misjoin) > 0u, "RED: a log one index off");
    CHECK(sim_red(red_wrong_token) > 0u, "RED: a wrong token in the log");
    CHECK(sim_red(red_break) > 0u, "RED: a cursor break on the card");
    CHECK(sim_red(red_shipped_image) > 0u, "RED: no core carries the timeline image (shipped set)");
    CHECK(sim_red(red_puller_without_image) == 0u,
          "a core of a family with no timeline build (the puller) is listed, not RED");
    CHECK(sim_red(red_matmul_without_image) > 0u,
          "RED: a matmul member without magic (its family IS in the set)");
    CHECK(sim_red(red_header_unread) > 0u, "RED: a failed header read, even on a puller core");
    CHECK(sim_red(red_bad_stream) > 0u, "RED: a stream that does not decode");
    CHECK(sim_red(red_stale_generation) > 0u, "RED: a stale generation");
    CHECK(sim_red(red_unlogged_op) > 0u, "RED: a descriptor the host did not log");
    if (!s)
        return;
    /* the control: 10 us too long on the card */
    sim_scenario(s, 27000u);
    s->truth[4].end[0] += 13500u;
    sim_build(s, synced, on);
    if (sim_join(s, PN_TT_TL_ALIGN_AUTO, &join) == 0) {
        control = pn_tt_tl_control_check(s->ops, SIM_OPS, &join, HZ, 30e-6);
        CHECK(control.found && !control.card_ok, "RED: a control 10 us longer than asked");
        pn_tt_tl_join_free(&join);
    }
    /* a 20 ms control the host timed at 27 ms: the card's clock is not 1.35 GHz */
    sim_scenario(s, 27000000u);
    sim_build(s, synced, on);
    if (sim_join(s, PN_TT_TL_ALIGN_AUTO, &join) == 0) {
        control = pn_tt_tl_control_check(s->ops, SIM_OPS, &join, HZ, 27e-3);
        CHECK(control.found && control.card_ok && !control.host_ok,
              "RED: the host's 27 ms against the card's 20 ms (wrong tick rate)");
        control = pn_tt_tl_control_check(s->ops, SIM_OPS, &join, HZ, 20.05e-3);
        CHECK(control.host_ok, "the same control agrees with a 20.05 ms host time");
        pn_tt_tl_join_free(&join);
    }
    /* the control past a full stream: its record comes from the header's DELAY slot */
    sim_scenario(s, 27000u);
    sim_build(s, synced, on);
    {
        uint32_t *h = s->cores[1].header[PN_TT_TL_BRISC];

        s->cores[1].recorded[PN_TT_TL_BRISC] = 1u; /* the stream held only the matmul */
        h[PN_TT_TL_HDR_DELAY_INDEX] = 21u;
        h[PN_TT_TL_HDR_DELAY_PICKUP] = s->truth[4].pick[0];
        h[PN_TT_TL_HDR_DELAY_CODES] =
            PN_TT_TL_CODE_NONE | (pn_tt_tl_encode(s->truth[4].end[0] - s->truth[4].pick[0]) << 16);
        h[PN_TT_TL_HDR_DELAY_GEN] = s->arm;
    }
    if (sim_join(s, PN_TT_TL_ALIGN_AUTO, &join) == 0) {
        control = pn_tt_tl_control_check(s->ops, SIM_OPS, &join, HZ, 20.5e-6);
        CHECK(join.red == 0u && join.overflow == 1u && join.delay_rescued == 1u,
              "the control past the stream is rescued from the header slot, no RED");
        CHECK(control.found && control.card_ok, "the rescued control reads 20.07 us [ok]");
        pn_tt_tl_join_free(&join);
    }
    s->cores[1].header[PN_TT_TL_BRISC][PN_TT_TL_HDR_DELAY_GEN] ^= 4u;
    if (sim_join(s, PN_TT_TL_ALIGN_AUTO, &join) == 0) {
        control = pn_tt_tl_control_check(s->ops, SIM_OPS, &join, HZ, 20.5e-6);
        CHECK(!control.found, "RED: a header slot of another generation is not the control");
        pn_tt_tl_join_free(&join);
    }
    free(s);
}

static void test_family_base(void)
{
    char out[32];

    printf("names: family base\n");
    pn_tt_tl_family_base("matmul m12", out, sizeof(out));
    CHECK(strcmp(out, "matmul") == 0, "matmul m12 -> matmul");
    pn_tt_tl_family_base("eltwise-member", out, sizeof(out));
    CHECK(strcmp(out, "eltwise") == 0, "eltwise-member -> eltwise");
    pn_tt_tl_family_base("gdn m1", out, sizeof(out));
    CHECK(strcmp(out, "gdn") == 0, "gdn m1 -> gdn");
    pn_tt_tl_family_base("render-widen", out, sizeof(out));
    CHECK(strcmp(out, "render-widen") == 0, "render-widen stays");
    pn_tt_tl_family_base("head-norm", out, sizeof(out));
    CHECK(strcmp(out, "head-norm") == 0, "head-norm stays");
}

int main(void)
{
    test_wire();
    test_code();
    test_stream();
    test_join_recovers();
    test_report_math();
    test_reds();
    test_family_base();
    printf("\n%d checks, %d failed\n", g_checked, g_failed);
    return g_failed ? 1 : 0;
}
