/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * test_tt_timeline_e2e.c — the P7.2 timeline's DEVICE GLUE (pn_tt_timeline.c) end to end
 * against a fake card: fake L1 behind the runtime's NoC accessor, and a card model that
 * stamps exactly as resident_queue_protocol.h's FT_TIMELINE helpers do. Compiled with
 * USE_TT, linked with stubs for the four things the glue calls outside itself. No card.
 *
 * The knob is read once a process, so each arm is its own invocation:
 *   off  PN_TT_TIMELINE unset: the stage wrapper is ft_tt_queue_stage() byte for byte and
 *        the boundary never touches the card (no L1 write at all) — the knob-off contract;
 *   on   a 3-core window (eltwise, two matmul members, one group sequence) plus the 20 us
 *        control: the summary must read RED 0 and the control [ok] [ok];
 *   red  the same with the card dropping one stamp: the summary must read RED;
 *   full streams of two records: descriptors past the stream are counted, still RED 0, and
 *        the control (past the stream) is rescued from its header slot [ok].
 */

#include "../src/accel/tt/pn_tt_timeline.h"
#include "../src/accel/tt/pn_tt_device_internal.h"
#include "../src/accel/tt/pn_tt_timeline_wire.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static int g_failed = 0;
static int g_checked = 0;

#define CHECK(cond, msg) do { \
    g_checked++; \
    if (!(cond)) { \
        g_failed++; \
        printf("  FAIL %s\n", (msg)); \
    } \
} while (0)

#define CORES 3
#define QBASE 0x170000u
#define QBYTES 0x10000u

/* ---------------------------------------------------------------- the fake card */

static uint8_t g_l1[CORES][QBYTES];
static uint32_t g_clock = 1000u;     /* the card's wall clock, one for every core */
static unsigned g_writes;            /* every NoC write the host made */
static bool g_drop_one;              /* red arm: one descriptor is never counted */
static uint32_t g_stream_limit;      /* full arm: a stream this many halfwords long */
static ft_tt_queue g_queue[CORES];

static int core_of(uint16_t x, uint16_t y)
{
    int c;

    for (c = 0; c < CORES; c++)
        if (g_queue[c].x == x && g_queue[c].y == y)
            return c;
    return -1;
}

static int fake_write(void *user, uint16_t x, uint16_t y, uint64_t addr, const void *src,
                      size_t bytes)
{
    int c = core_of(x, y);

    (void)user;
    g_writes++;
    /* The runtime's NoC accessor is WORD32 (ft_tt_noc.c): 4-byte address AND length. */
    if (c < 0 || addr < QBASE || addr + bytes > QBASE + QBYTES || (addr & 3u) || (bytes & 3u))
        return FT_TT_EINVAL;
    memcpy(&g_l1[c][addr - QBASE], src, bytes);
    return FT_TT_OK;
}

static int fake_read(void *user, uint16_t x, uint16_t y, uint64_t addr, void *dst, size_t bytes)
{
    int c = core_of(x, y);

    (void)user;
    if (c < 0 || addr < QBASE || addr + bytes > QBASE + QBYTES || (addr & 3u) || (bytes & 3u))
        return FT_TT_EINVAL;
    memcpy(dst, &g_l1[c][addr - QBASE], bytes);
    return FT_TT_OK;
}

static uint32_t *l1_word(int c, uint32_t offset)
{
    return (uint32_t *)&g_l1[c][offset];
}

/** One processor's model state: the kernel's file-scope statics and its stream. */
typedef struct {
    bool ready;
    uint32_t arm_seen;
    uint16_t stream[4096];
    pn_tt_tl_stream_writer writer;
} model_proc;

static model_proc g_model[CORES][2];

static void model_observe(int c, unsigned p, uint32_t arm)
{
    uint32_t *h = l1_word(c, PN_TT_TL_HEADER_OFFSET + p * PN_TT_TL_HEADER_BYTES);
    model_proc *m = &g_model[c][p];

    if (arm == m->arm_seen)
        return;
    if (arm) {
        h[PN_TT_TL_HDR_ON_CLOCK] = g_clock;
        h[PN_TT_TL_HDR_ON_GEN] = arm;
    } else {
        h[PN_TT_TL_HDR_OFF_CLOCK] = g_clock;
        h[PN_TT_TL_HDR_OFF_GEN] = m->arm_seen;
    }
    m->arm_seen = arm;
}

/** ftq_wait_for_work's entry (close) and its spin (observe), every core, both processors. */
static void model_idle_all(void)
{
    int c;
    unsigned p;

    for (c = 0; c < CORES; c++)
        for (p = 0; p < 2u; p++) {
            model_proc *m = &g_model[c][p];
            uint32_t *h = l1_word(c, PN_TT_TL_HEADER_OFFSET + p * PN_TT_TL_HEADER_BYTES);

            if (!m->ready) {
                m->arm_seen = *l1_word(c, PN_TT_TL_BLOCK_OFFSET);
                h[PN_TT_TL_HDR_PROCESSOR] = p;
                h[PN_TT_TL_HDR_MAGIC] = PN_TT_TL_MAGIC;
                m->ready = true;
            }
            model_observe(c, p, *l1_word(c, PN_TT_TL_BLOCK_OFFSET));
        }
}

/** Run one descriptor on core c: pickup, first event after `first` ticks (0 = none), end after
 *  `end` ticks — on each processor, the writer `lag` ticks behind the reader. */
static void model_run(int c, uint32_t index, uint32_t token, uint32_t first, uint32_t end,
                      uint32_t lag, bool count_it, bool delay)
{
    const uint32_t arm = *l1_word(c, PN_TT_TL_BLOCK_OFFSET);
    unsigned p;

    for (p = 0; p < 2u; p++) {
        uint32_t *h = l1_word(c, PN_TT_TL_HEADER_OFFSET + p * PN_TT_TL_HEADER_BYTES);
        const uint32_t pick = g_clock + p * lag;
        bool fresh = false;
        uint32_t k;

        model_observe(c, p, arm);
        if (arm == 0u || !count_it)
            continue;
        if (h[PN_TT_TL_HDR_GEN] != arm) {
            fresh = true;
            h[PN_TT_TL_HDR_COUNT] = 0u;
            h[PN_TT_TL_HDR_FIRST] = index;
            h[PN_TT_TL_HDR_HASH] = 0u;
            h[PN_TT_TL_HDR_BREAKS] = 0u;
            h[PN_TT_TL_HDR_GEN] = arm;
        }
        k = h[PN_TT_TL_HDR_COUNT];
        if (index != h[PN_TT_TL_HDR_FIRST] + k)
            h[PN_TT_TL_HDR_BREAKS]++;
        h[PN_TT_TL_HDR_HASH] = pn_tt_tl_hash_step(h[PN_TT_TL_HDR_HASH], token);
        h[PN_TT_TL_HDR_COUNT] = k + 1u;
        {
            model_proc *m = &g_model[c][p];
            const uint32_t fcode = first ? pn_tt_tl_encode(first) : PN_TT_TL_CODE_NONE;
            const uint32_t ecode = pn_tt_tl_encode(end + p * lag);
            uint32_t begin, limit, i;

            if (delay) {
                h[PN_TT_TL_HDR_DELAY_INDEX] = index;
                h[PN_TT_TL_HDR_DELAY_PICKUP] = pick;
                h[PN_TT_TL_HDR_DELAY_CODES] = fcode | (ecode << 16);
                h[PN_TT_TL_HDR_DELAY_GEN] = arm;
            }
            pn_tt_tl_span(g_queue[c].capacity, p, &begin, &limit);
            if (m->writer.halfwords == NULL || fresh) {
                memset(&m->writer, 0, sizeof(m->writer));
                m->writer.halfwords = m->stream;
                m->writer.limit = (limit - begin) / 2u;
                if (g_stream_limit)
                    m->writer.limit = g_stream_limit;
            }
            (void)pn_tt_tl_stream_append(&m->writer, pick, fcode, ecode);
            for (i = 0; i < m->writer.used; i++) {
                uint32_t run = 0u;
                const uint32_t at = pn_tt_tl_stream_offset(g_queue[c].capacity, begin + 2u * i,
                                                           &run);

                memcpy(&g_l1[c][at], &m->stream[i], 2u);
            }
            h[PN_TT_TL_HDR_USED] = m->writer.used * 2u;
        }
    }
    g_clock += end + 2u * lag + 500u;
}

/* ---------------------------------------------------------------- S2 and the group block */

/* What else lives in the queue region (ft_tt_queue.h): the timeline must never write there.
 * The S2 range is REWRITTEN every unit (the puller's sidecar writes, the host's zeroing at an
 * arm), so a timeline byte placed there would also be destroyed and read back wrong. */
static const uint32_t g_foreign[][2] = {
    { 0x100u, 0x200u },    /* the 8-slot ring */
    { 0x1000u, 0x1040u },  /* MoE mailbox */
    { 0x2000u, 0xF000u },  /* parameter cache + rotating slots */
    { 0xF000u, 0xF840u },  /* group block, 256 members */
    { 0xF900u, 0xFA08u },  /* pull table */
    { 0xFB00u, 0xFEF0u },  /* pull sweep */
    { 0xFF00u, 0xFF10u },  /* pull scratch */
};
#define S2_BEGIN 0x900u
#define S2_END 0xE20u

static void foreign_fill(uint8_t pattern)
{
    int c;
    size_t k;

    for (c = 0; c < CORES; c++)
        for (k = 0; k < sizeof(g_foreign) / sizeof(g_foreign[0]); k++)
            memset(&g_l1[c][g_foreign[k][0]], pattern, g_foreign[k][1] - g_foreign[k][0]);
}

/** S2 on: the puller rewrites the sidecar range with `pattern` (as a unit's entries would). */
static void s2_rewrite(uint8_t pattern)
{
    int c;

    for (c = 0; c < CORES; c++)
        memset(&g_l1[c][S2_BEGIN], pattern, S2_END - S2_BEGIN);
}

static bool foreign_intact(uint8_t pattern, uint8_t s2_pattern)
{
    int c;
    size_t k;
    uint32_t a;

    for (c = 0; c < CORES; c++) {
        for (k = 0; k < sizeof(g_foreign) / sizeof(g_foreign[0]); k++)
            for (a = g_foreign[k][0]; a < g_foreign[k][1]; a++)
                if (g_l1[c][a] != pattern)
                    return false;
        for (a = S2_BEGIN; a < S2_END; a++)
            if (g_l1[c][a] != s2_pattern)
                return false;
    }
    return true;
}

/* ---------------------------------------------------------------- stubs */

int ft_tt_queue_stage(const ft_tt_noc_access *noc, ft_tt_queue *queue,
                      ft_tt_queue_descriptor *descriptors, uint32_t count)
{
    uint32_t i;

    (void)noc;
    if (!queue || !descriptors || count == 0u)
        return FT_TT_EINVAL;
    for (i = 0; i < count; i++)
        descriptors[i].token = queue->run_nonce ^ ((queue->issued + i + 1u) * 0x9E3779B9u);
    queue->staged += count;
    queue->issued += count;
    return FT_TT_OK;
}

const char *ft_tt_queue_opcode_string(uint32_t opcode)
{
    return opcode == FT_TT_QUEUE_OP_DELAY ? "delay" : "op";
}

const char *ft_tt_op_vector_function_name(ft_tt_op_vector_function function)
{
    return function == 1 ? "silu" : "add";
}

bool pn_tt_dispatch_quiet(void)
{
    return true;
}

int pn_tt_matmul_group_delay(pn_tt_device *device, uint32_t member, uint32_t ticks)
{
    ft_tt_queue_descriptor d = { 0 };
    struct timespec wait = { 0, 0 };
    const uint32_t index = g_queue[1].issued;

    (void)member;
    d.opcode = FT_TT_QUEUE_OP_DELAY;
    d.a0 = ticks;
    if (pn_tt_timeline_queue_stage(&device->runtime.noc, &g_queue[1], &d, 1u, "control",
                                   NULL) != FT_TT_OK)
        return -1;
    model_run(1, index, d.token, 0u, ticks + 100u, 50u, true, true);
    /* the host's stopwatch must see at least the card's time */
    wait.tv_nsec = (long)((double)ticks / 1.35e9 * 1e9) + 5000L;
    nanosleep(&wait, NULL);
    return 0;
}

/* ---------------------------------------------------------------- the host side */

static void stage_run(pn_tt_device *device, int c, uint32_t opcode, uint32_t function, uint32_t a5,
                      const char *family, uint32_t first, uint32_t end, bool count_it)
{
    ft_tt_queue_descriptor d = { 0 };
    uint32_t params[16] = { 0 };
    const uint32_t index = g_queue[c].issued;

    params[0] = function;
    params[1] = 8u;
    params[FT_TT_QUEUE_MATMUL_TILE_INNER] = 8u;
    params[FT_TT_QUEUE_MATMUL_TILE_COLS] = 4u;
    d.opcode = opcode;
    d.a0 = QBASE + 0x9000u;
    d.a5 = a5;
    CHECK(pn_tt_timeline_queue_stage(&device->runtime.noc, &g_queue[c], &d, 1u, family, params) ==
              FT_TT_OK, "the wrapper stages");
    model_run(c, index, d.token, first, end, 80u, count_it, false);
}

/** One decode unit of the scenario: add, a two-member matmul (one sequence), silu. */
static void unit_ops(pn_tt_device *device, int unit)
{
    pn_tt_timeline_layer(0, 's');
    stage_run(device, 0, FT_TT_QUEUE_OP_ELTWISE, 0u, 0u, "eltwise", 400u, 3000u, true);
    stage_run(device, 1, FT_TT_QUEUE_OP_MATMUL, 0u, 9u + (uint32_t)unit, "matmul m0", 300u,
              20000u, true);
    stage_run(device, 2, FT_TT_QUEUE_OP_MATMUL, 0u, 9u + (uint32_t)unit, "matmul m1", 300u,
              19000u, !(g_drop_one && unit == 1));
    stage_run(device, 0, FT_TT_QUEUE_OP_ELTWISE, 1u, 0u, "eltwise", 400u, 2500u, true);
    /* an ODD count on the eltwise core over the window (3 + 2 units = ... odd per unit at
     * 3): a stream of an odd number of 6-byte records is 2 mod 4 bytes long, which the
     * WORD32 accessor refuses unless the read is rounded (run 3's attention cores) */
    stage_run(device, 0, FT_TT_QUEUE_OP_ELTWISE, 1u, 0u, "eltwise", 400u, 2600u, true);
    model_idle_all();
}

static pn_tt_device *fake_device(void)
{
    pn_tt_device *device = calloc(1u, sizeof(*device));
    int c;

    if (!device)
        return NULL;
    device->runtime.noc.write = fake_write;
    device->runtime.noc.read = fake_read;
    for (c = 0; c < CORES; c++) {
        memset(&g_queue[c], 0, sizeof(g_queue[c]));
        g_queue[c].x = (uint16_t)(1 + c);
        g_queue[c].y = (uint16_t)(2 + c);
        g_queue[c].control_address = QBASE;
        g_queue[c].capacity = 8u;
        g_queue[c].run_nonce = 0x1234u + (uint32_t)c;
    }
    return device;
}

/** A core lent to another family (prefill LEND) comes back with that image's headers: both
 *  processors' magic, an old generation and counts. */
static void plant_stale_headers(int c)
{
    unsigned p;

    for (p = 0; p < PN_TT_TL_PROCESSORS; p++) {
        uint32_t *h = l1_word(c, PN_TT_TL_HEADER_OFFSET + p * PN_TT_TL_HEADER_BYTES);

        h[PN_TT_TL_HDR_MAGIC] = PN_TT_TL_MAGIC;
        h[PN_TT_TL_HDR_GEN] = 0x77u;
        h[PN_TT_TL_HDR_COUNT] = 5u;
    }
}

static bool headers_clear(int c)
{
    uint32_t w;

    for (w = 0; w < PN_TT_TL_PROCESSORS * PN_TT_TL_HEADER_WORDS; w++)
        if (*l1_word(c, PN_TT_TL_HEADER_OFFSET + 4u * w) != 0u)
            return false;
    return true;
}

static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    char *text = NULL;
    long size;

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

static void test_off(void)
{
    pn_tt_device *device = fake_device();
    ft_tt_queue direct, wrapped;
    ft_tt_queue_descriptor a[2] = { { 0x09u, 0, 1, 2, 3, 4, 5, 6 }, { 0x08u, 0, 7, 8, 9, 10, 11, 0 } };
    ft_tt_queue_descriptor b[2];
    int u;

    printf("off: PN_TT_TIMELINE unset\n");
    if (!device)
        return;
    unsetenv("PN_TT_TIMELINE");
    memcpy(b, a, sizeof(a));
    direct = g_queue[0];
    wrapped = g_queue[0];
    CHECK(ft_tt_queue_stage(&device->runtime.noc, &direct, a, 2u) ==
              pn_tt_timeline_queue_stage(&device->runtime.noc, &wrapped, b, 2u, "eltwise", NULL),
          "the wrapper returns ft_tt_queue_stage()'s code");
    CHECK(memcmp(a, b, sizeof(a)) == 0, "the wrapper stamps the same descriptors");
    CHECK(memcmp(&direct, &wrapped, sizeof(direct)) == 0, "the wrapper leaves the same queue");
    g_writes = 0u;
    for (u = 0; u < 6; u++) {
        pn_tt_timeline_boundary(device, "cycle");
        unit_ops(device, u);
    }
    pn_tt_timeline_finish(device);
    *l1_word(1, PN_TT_TL_HEADER_OFFSET) = PN_TT_TL_MAGIC;
    CHECK(pn_tt_timeline_clear_headers(&device->runtime.noc, g_queue[1].x, g_queue[1].y) ==
              FT_TT_OK && *l1_word(1, PN_TT_TL_HEADER_OFFSET) == PN_TT_TL_MAGIC,
          "knob off: a residency start leaves the headers alone");
    CHECK(g_writes == 0u, "knob off: not one NoC write from the timeline");
    CHECK(*l1_word(0, PN_TT_TL_BLOCK_OFFSET) == 0u, "knob off: the arm word stays 0");
    free(device);
}

static void test_on(int mode)
{
    const bool red = mode == 1, full = mode == 2;
    const char *tsv_path = red    ? "build/test_tt_timeline_e2e_red.tsv"
                           : full ? "build/test_tt_timeline_e2e_full.tsv"
                                  : "build/test_tt_timeline_e2e.tsv";
    char summary_path[256];
    pn_tt_device *device = fake_device();
    char *summary, *tsv;
    int u, rows = 0;
    const char *at;

    printf("%s: a 3-core window%s\n", red ? "red" : full ? "full" : "on",
           red ? ", one stamp dropped" : full ? ", streams of 2 records" : "");
    if (!device)
        return;
    (void)mkdir("build", 0755);
    g_drop_one = red;
    g_stream_limit = full ? 6u : 0u;
    setenv("PN_TT_TIMELINE", tsv_path, 1);
    setenv("PN_TT_TIMELINE_FROM", "2", 1);
    setenv("PN_TT_TIMELINE_COUNT", "2", 1);
    setenv("PN_TT_TIMELINE_CONTROL", "20", 1);
    setenv("PN_TT_TIMELINE_ALIGN", "raw", 1);
    snprintf(summary_path, sizeof(summary_path), "%s.summary.txt", tsv_path);
    remove(tsv_path);
    remove(summary_path);
    foreign_fill(0xA5u);
    if (mode == 0) {
        plant_stale_headers(1);
        CHECK(pn_tt_timeline_clear_headers(&device->runtime.noc, g_queue[1].x, g_queue[1].y) ==
                  FT_TT_OK && headers_clear(1),
              "a residency start outside a window wipes a lent core's stale headers");
        CHECK(foreign_intact(0xA5u, 0x00u), "and writes nothing past the two headers");
    }
    model_idle_all();
    for (u = 0; u < 4; u++) {
        pn_tt_timeline_phase(u % 2 ? "mtp" : "verify");
        s2_rewrite((uint8_t)(0x30u + u)); /* S2 on: the region changes under every unit */
        pn_tt_timeline_boundary(device, "cycle");
        model_idle_all();
        if (u < 3)
            unit_ops(device, u);
        if (mode == 0 && u == 2) {
            const unsigned before = g_writes;

            CHECK(pn_tt_timeline_clear_headers(&device->runtime.noc, g_queue[0].x,
                                               g_queue[0].y) == FT_TT_OK &&
                      g_writes == before && !headers_clear(0),
                  "inside a window a residency start keeps the headers (a relaunch's records)");
        }
    }
    CHECK(foreign_intact(0xA5u, 0x33u),
          "S2 on: the timeline wrote nothing into S2's range, the ring, the group block, the "
          "pull table/sweep/scratch, the mailbox or the parameter cache");
    summary = slurp(summary_path);
    tsv = slurp(tsv_path);
    CHECK(summary != NULL && tsv != NULL, "the TSV and the summary were written");
    if (summary && tsv) {
        for (at = tsv; (at = strchr(at, '\n')) != NULL; at++)
            rows++;
        CHECK(rows == 1 + 2 * 5 + 1, "TSV: header + 2 units x 5 descriptors + the control");
        if (full) {
            CHECK(strstr(summary, "; RED 0\n") != NULL, "full streams: still RED 0");
            CHECK(strstr(summary, "past the stream") && !strstr(summary, "(0 without a record"),
                  "full streams: the descriptors past the stream are counted");
            CHECK(strstr(summary, "card 20.") && strstr(summary, "us [ok], host wall"),
                  "full streams: the control is rescued from the header slot [ok]");
            CHECK(strstr(summary, "taken from the header slot") != NULL, "and the summary says so");
        } else if (!red) {
            CHECK(strstr(summary, "; RED 0\n") != NULL, "summary: RED 0 on a faithful card");
            CHECK(strstr(summary, "0 on 0 uninstrumented core(s)") != NULL &&
                      strstr(summary, "UNINSTRUMENTED") == NULL && strstr(summary, "UNREAD") == NULL,
                  "summary: every core read and instrumented (odd stream lengths included)");
            CHECK(strstr(summary, "(0 without a record") != NULL,
                  "summary: every descriptor has a record, the control's too");
            CHECK(strstr(summary, "card 20.") && strstr(summary, "us [ok], host wall"),
                  "summary: the control reads 20.x us on the card [ok]");
            /* host_ok itself is scored in test_tt_timeline.c: this host's sleep granularity
             * is not the card's link, so only the measurement's presence is checked here */
            CHECK(strstr(summary, "host wall ") != NULL && !strstr(summary, "host wall 0.00"),
                  "summary: the control was host-timed");
            CHECK(strstr(summary, "matmul/k8n4#1@s") != NULL, "summary: the op names");
            CHECK(strstr(tsv, "\teltwise\teltwise/add#1@s\tadd\t") != NULL, "TSV: labels");
        } else {
            CHECK(strstr(summary, "; RED 0\n") == NULL && strstr(summary, "NOT trustworthy"),
                  "summary: RED when the card dropped one stamp");
        }
    }
    CHECK(*l1_word(0, PN_TT_TL_BLOCK_OFFSET) == 0u, "the window disarmed the cores");
    free(summary);
    free(tsv);
    free(device);
}

int main(int argc, char **argv)
{
    const char *arm = argc > 1 ? argv[1] : "off";

    if (strcmp(arm, "off") == 0)
        test_off();
    else if (strcmp(arm, "on") == 0)
        test_on(0);
    else if (strcmp(arm, "red") == 0)
        test_on(1);
    else if (strcmp(arm, "full") == 0)
        test_on(2);
    else
        CHECK(false, "arm is off, on, red or full");
    printf("\n%s: %d checks, %d failed\n", arm, g_checked, g_failed);
    return g_failed ? 1 : 0;
}
