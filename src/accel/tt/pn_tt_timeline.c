/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline.c
 * @brief The per-descriptor CARD TIMELINE, host half (see pn_tt_timeline.h).
 *
 * @status Complete; card-checked on Qwen3.8 (Nex-n2 qwen38_tt_usable/s3_timeline).
 * @issues None
 * @todo None
 */
#ifdef USE_TT

#include "pn_tt_timeline.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "pn_tt_device_internal.h"
#include "pn_tt_dispatch.h"
#include "pn_tt_matmul_group.h"
#include "pn_tt_timeline_join.h"
#include "pn_tt_timeline_report.h"

#include "tt/ft_tt_op_vector.h"

#define TL_MAX_QUEUES 256u
#define TL_PARAM_CACHE 8192u            /* open-addressed (core, a0) -> label, a power of two */

enum { TL_IDLE = 0, TL_ARMED = 1, TL_DONE = 2 };

typedef struct {
    uint16_t x, y;
    uint32_t control;
    uint32_t capacity;                  /* ring slots: the stream starts past them */
} tl_queue;

typedef struct {
    uint64_t key;                       /* x << 48 | y << 32 | a0; 0 = empty */
    uint32_t tiles;
    char function[PN_TT_TL_NAME_BYTES];
} tl_label;

static struct {
    int enabled;                        /* -1 not read yet */
    char path[512];
    uint32_t from, count, control_us;
    double hz;
    pn_tt_tl_align align;
    tl_queue queues[TL_MAX_QUEUES];
    uint32_t queue_count;
    uint32_t queues_dropped;            /* past TL_MAX_QUEUES: never armed, reported */
    int state;
    uint32_t units_seen;
    uint32_t unit;                      /* the window unit being staged, from 0 */
    uint32_t arm;
    double arm_host[TL_MAX_QUEUES];
    pn_tt_tl_op *ops;
    size_t op_count, op_capacity;
    uint64_t ops_dropped;               /* no memory for the log: reported as RED */
    uint32_t seq;
    char phase[PN_TT_TL_NAME_BYTES];
    int layer;
    char kind;
    double control_host_seconds;
    double window_host_start;           /* host clock just after the arm writes */
    char uninstrumented[128];           /* families with no timeline build */
} g_tl = { .enabled = -1, .layer = PN_TT_TL_LAYER_PRE, .kind = '-' };

static uint32_t tl_env_u32(const char *name, uint32_t fallback)
{
    const char *value = getenv(name);

    return (value && *value) ? (uint32_t)strtoul(value, NULL, 0) : fallback;
}

static bool tl_enabled(void)
{
    const char *path, *align, *hz;

    if (g_tl.enabled >= 0)
        return g_tl.enabled != 0;
    path = getenv("PN_TT_TIMELINE");
    g_tl.enabled = (path && *path) ? 1 : 0;
    if (!g_tl.enabled)
        return false;
    snprintf(g_tl.path, sizeof(g_tl.path), "%s", path);
    g_tl.from = tl_env_u32("PN_TT_TIMELINE_FROM", 3u);
    g_tl.count = tl_env_u32("PN_TT_TIMELINE_COUNT", 1u);
    g_tl.control_us = tl_env_u32("PN_TT_TIMELINE_CONTROL", 0u);
    if (g_tl.from == 0u)
        g_tl.from = 1u;
    if (g_tl.count == 0u)
        g_tl.count = 1u;
    hz = getenv("PN_TT_TIMELINE_HZ");
    g_tl.hz = (hz && *hz) ? strtod(hz, NULL) : 1.35e9;
    if (!(g_tl.hz > 0.0))
        g_tl.hz = 1.35e9;
    align = getenv("PN_TT_TIMELINE_ALIGN");
    g_tl.align = PN_TT_TL_ALIGN_AUTO;
    if (align && strcmp(align, "raw") == 0)
        g_tl.align = PN_TT_TL_ALIGN_RAW;
    else if (align && strcmp(align, "broadcast") == 0)
        g_tl.align = PN_TT_TL_ALIGN_BROADCAST;
    snprintf(g_tl.phase, sizeof(g_tl.phase), "decode");
    {
        const char *none = getenv("PN_TT_TIMELINE_UNINSTRUMENTED");

        snprintf(g_tl.uninstrumented, sizeof(g_tl.uninstrumented), "%s",
                 none ? none : PN_TT_TL_UNINSTRUMENTED_DEFAULT);
    }
    fprintf(stderr, "pn_tt: TIMELINE on -> %s: units %u..%u, control %u us, %.4g ticks/s "
                    "(needs the FT_TIMELINE programs under PN_TT_PROGRAM_DIR)\n",
            g_tl.path, g_tl.from, g_tl.from + g_tl.count - 1u, g_tl.control_us, g_tl.hz);
    return true;
}

static void tl_register_queue(const ft_tt_queue *queue)
{
    uint32_t i;

    for (i = 0; i < g_tl.queue_count; i++)
        if (g_tl.queues[i].x == queue->x && g_tl.queues[i].y == queue->y &&
            g_tl.queues[i].control == queue->control_address)
            return;
    if (g_tl.queue_count == TL_MAX_QUEUES) {
        g_tl.queues_dropped++;
        return;
    }
    g_tl.queues[g_tl.queue_count].capacity = queue->capacity;
    g_tl.queues[g_tl.queue_count].x = queue->x;
    g_tl.queues[g_tl.queue_count].y = queue->y;
    g_tl.queues[g_tl.queue_count++].control = queue->control_address;
}

/** Function name and tiles of a descriptor from its parameter block. */
static void tl_label_of(uint32_t opcode, const uint32_t *parameters, char *function,
                        size_t size, uint32_t *tiles)
{
    *tiles = 0u;
    if (parameters && opcode == FT_TT_QUEUE_OP_ELTWISE) {
        snprintf(function, size, "%s",
                 ft_tt_op_vector_function_name((ft_tt_op_vector_function)parameters[0]));
        *tiles = parameters[1];
    } else if (parameters && opcode == FT_TT_QUEUE_OP_MATMUL) {
        const uint32_t kt = parameters[FT_TT_QUEUE_MATMUL_TILE_INNER];
        const uint32_t nt = parameters[FT_TT_QUEUE_MATMUL_TILE_COLS];

        snprintf(function, size, "k%un%u", (unsigned)kt, (unsigned)nt);
        *tiles = kt * nt;
    } else {
        snprintf(function, size, "%s", ft_tt_queue_opcode_string(opcode));
    }
}

static bool tl_log_reserve(size_t more)
{
    pn_tt_tl_op *grown;
    size_t capacity = g_tl.op_capacity ? g_tl.op_capacity : 4096u;

    while (capacity < g_tl.op_count + more)
        capacity *= 2u;
    if (capacity == g_tl.op_capacity)
        return true;
    grown = realloc(g_tl.ops, capacity * sizeof(*grown));
    if (!grown)
        return false;
    g_tl.ops = grown;
    g_tl.op_capacity = capacity;
    return true;
}

static void tl_note(const ft_tt_queue *queue, uint32_t first, const ft_tt_queue_descriptor *d,
                    uint32_t count, const char *family, const uint32_t *parameters)
{
    uint32_t i;

    tl_register_queue(queue);
    if (g_tl.state != TL_ARMED)
        return;
    if (!tl_log_reserve(count)) {
        g_tl.ops_dropped += count;
        return;
    }
    for (i = 0; i < count; i++) {
        pn_tt_tl_op *op = &g_tl.ops[g_tl.op_count++];

        memset(op, 0, sizeof(*op));
        op->x = queue->x;
        op->y = queue->y;
        op->index = first + i;
        op->opcode = d[i].opcode;
        op->token = d[i].token;
        op->a0 = d[i].a0;
        op->group_sequence = d[i].a5;
        op->layer = g_tl.layer;
        op->layer_kind = g_tl.kind;
        op->unit = g_tl.unit;
        op->seq = g_tl.seq++;
        snprintf(op->family, sizeof(op->family), "%s", family ? family : "?");
        snprintf(op->phase, sizeof(op->phase), "%s", g_tl.phase);
        tl_label_of(op->opcode, parameters, op->function, sizeof(op->function), &op->tiles);
        /* A cached block is labelled at the end, from L1 (its words never change). */
        if (!parameters && (op->opcode == FT_TT_QUEUE_OP_ELTWISE ||
                            op->opcode == FT_TT_QUEUE_OP_MATMUL))
            op->function[0] = '\0';
    }
}

int pn_tt_timeline_queue_stage(const ft_tt_noc_access *noc, ft_tt_queue *queue,
                               ft_tt_queue_descriptor *descriptors, uint32_t count,
                               const char *family, const uint32_t *parameters)
{
    uint32_t first;
    int rc;

    if (!tl_enabled() || !queue)
        return ft_tt_queue_stage(noc, queue, descriptors, count);
    first = queue->issued;
    rc = ft_tt_queue_stage(noc, queue, descriptors, count);
    if (rc == FT_TT_OK)
        tl_note(queue, first, descriptors, count, family, parameters);
    return rc;
}

int pn_tt_timeline_clear_headers(const ft_tt_noc_access *noc, uint16_t x, uint16_t y)
{
    static const uint8_t zeros[PN_TT_TL_PROCESSORS * PN_TT_TL_HEADER_BYTES];

    /* Inside a window a relaunch keeps its header by design (ftq_tl_close); outside one, a
     * header left by another image is wiped so a shipped image on this core reads absent. */
    if (!noc || !tl_enabled() || g_tl.state == TL_ARMED)
        return FT_TT_OK;
    return noc->write(noc->user, x, y, FT_TT_OP_QUEUE_BASE + PN_TT_TL_HEADER_OFFSET, zeros,
                      sizeof(zeros));
}

void pn_tt_timeline_phase(const char *phase)
{
    if (tl_enabled())
        snprintf(g_tl.phase, sizeof(g_tl.phase), "%s", phase ? phase : "?");
}

void pn_tt_timeline_layer(int layer, char kind)
{
    g_tl.layer = layer;
    g_tl.kind = kind;
}

static double tl_now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/** Write `value` into every known queue's arm word; `when` gets each write's host time. */
static void tl_write_arm(pn_tt_device *device, uint32_t value, double *when)
{
    uint32_t i;

    for (i = 0; i < g_tl.queue_count; i++) {
        const tl_queue *q = &g_tl.queues[i];
        int rc = device->runtime.noc.write(device->runtime.noc.user, q->x, q->y,
                                           q->control + PN_TT_TL_BLOCK_OFFSET, &value,
                                           sizeof(value));

        if (when)
            when[i] = tl_now();
        if (rc != FT_TT_OK)
            fprintf(stderr, "pn_tt: TIMELINE arm write to (%u,%u) failed (%d)\n",
                    (unsigned)q->x, (unsigned)q->y, rc);
    }
}

static void tl_arm(pn_tt_device *device)
{
    uint32_t arm = (uint32_t)time(NULL) * 2654435761u ^ (uint32_t)getpid() ^ 0x5A5A0001u;

    if (arm == 0u)
        arm = 1u;
    g_tl.arm = arm;
    g_tl.op_count = 0u;
    g_tl.ops_dropped = 0u;
    g_tl.seq = 0u;
    g_tl.unit = 0u;
    g_tl.control_host_seconds = 0.0;
    tl_write_arm(device, arm, g_tl.arm_host);
    g_tl.state = TL_ARMED;
    g_tl.window_host_start = tl_now();
    fprintf(stderr, "pn_tt: TIMELINE armed generation 0x%08x on %u cores at unit %u\n", arm,
            (unsigned)g_tl.queue_count, (unsigned)g_tl.units_seen);
}

/** The negative control: a DELAY of `control_us` on matmul member 0, timed by the host. */
static void tl_control(pn_tt_device *device)
{
    const uint32_t ticks = (uint32_t)((double)g_tl.control_us * 1e-6 * g_tl.hz);
    double started;

    if (g_tl.control_us == 0u)
        return;
    pn_tt_timeline_phase("control");
    pn_tt_timeline_layer(PN_TT_TL_LAYER_CONTROL, '-');
    started = tl_now();
    if (pn_tt_matmul_group_delay(device, 0u, ticks) != 0) {
        fprintf(stderr, "pn_tt: TIMELINE control DELAY refused (no idle matmul member 0)\n");
        return;
    }
    g_tl.control_host_seconds = tl_now() - started;
}

/**
 * One core's headers and its two streams, decoded. `core->read_ok` is the HEADER read alone
 * (false prints UNREAD, RED); a stream that cannot be read or decoded is `stream_bad` on its
 * processor (RED), never "no image".
 *
 * The runtime's NoC accessor is WORD32 (ft_tt_noc.c: 4-byte address AND length), and a
 * stream of an odd number of 6-byte records is 2 mod 4 bytes long: each read is rounded up
 * to whole words. That stays inside the processor's span — the span is a multiple of 16 and
 * `used` is even, so a used length of 2 mod 4 is at least 2 bytes short of it — and every
 * L1 run starts 16-byte aligned. Card run 3 lost its four attention cores (17 descriptors a
 * cycle) and matmul member 0 with the control (525) to exactly this.
 */
static void tl_read_core(pn_tt_device *device, const tl_queue *q, pn_tt_tl_core *core)
{
    const ft_tt_noc_access *noc = &device->runtime.noc;
    uint16_t stream[4096u]; /* 8 KiB: more than half of the whole stream (6,832 B at 8 slots) */
    unsigned p;

    core->x = q->x;
    core->y = q->y;
    core->read_ok = noc->read(noc->user, q->x, q->y, q->control + PN_TT_TL_HEADER_OFFSET,
                              core->header, sizeof(core->header)) == FT_TT_OK;
    for (p = 0; p < PN_TT_TL_PROCESSORS && core->read_ok; p++) {
        uint32_t begin, limit, used = core->header[p][PN_TT_TL_HDR_USED], done = 0u;
        bool ok = true;

        if (core->header[p][PN_TT_TL_HDR_MAGIC] != PN_TT_TL_MAGIC ||
            core->header[p][PN_TT_TL_HDR_GEN] != g_tl.arm)
            continue;
        pn_tt_tl_span(q->capacity, p, &begin, &limit);
        if (used > limit - begin || (used & 1u) != 0u || used + 4u > sizeof(stream)) {
            core->stream_bad[p] = true;
            continue;
        }
        /* The stream crosses up to three L1 runs (ring tail, segment A, segment B). */
        while (done < used && ok) {
            uint32_t run = 0u;
            const uint32_t offset = pn_tt_tl_stream_offset(q->capacity, begin + done, &run);

            if (run > used - done)
                run = (used - done + 3u) & ~3u;
            ok = noc->read(noc->user, q->x, q->y, q->control + offset,
                           (uint8_t *)stream + done, run) == FT_TT_OK;
            done += run;
        }
        if (!ok) {
            fprintf(stderr, "pn_tt: TIMELINE (%u,%u) %s stream read failed (%u bytes)\n",
                    (unsigned)q->x, (unsigned)q->y, p ? "ncrisc" : "brisc", (unsigned)used);
            core->stream_bad[p] = true;
            continue;
        }
        core->recorded[p] = pn_tt_tl_stream_decode(stream, used / 2u, core->records[p],
                                                   PN_TT_TL_MAX_RECORDS, &core->stream_bad[p]);
    }
}

/** Label every op staged from a cached parameter block by reading the block from L1 once
 *  per (core, address). Rotating slots have been rewritten since and stay "?". */
static void tl_resolve_labels(pn_tt_device *device)
{
    tl_label *cache = calloc(TL_PARAM_CACHE, sizeof(*cache));
    size_t i;

    if (!cache) {
        fprintf(stderr, "pn_tt: TIMELINE no memory to label cached ops (left \"?\")\n");
        return;
    }
    for (i = 0; i < g_tl.op_count; i++) {
        pn_tt_tl_op *op = &g_tl.ops[i];
        const uint32_t control = FT_TT_OP_QUEUE_BASE;
        const uint64_t key = ((uint64_t)op->x << 48) | ((uint64_t)op->y << 32) | op->a0;
        uint32_t slot = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 51) & (TL_PARAM_CACHE - 1u);
        uint32_t words[FT_TT_QUEUE_PARAM_WORDS];

        if (op->function[0] != '\0')
            continue;
        if (!((op->a0 >= control + FT_TT_QUEUE_PARAM_CACHE_OVERFLOW_OFFSET &&
               op->a0 < control + FT_TT_QUEUE_MATMUL_PARAM_OFFSET) ||
              (op->a0 >= control + FT_TT_QUEUE_PARAM_CACHE_OFFSET &&
               op->a0 < control + FT_TT_QUEUE_GROUP_OFFSET))) {
            snprintf(op->function, sizeof(op->function), "?");
            continue;
        }
        while (cache[slot].key != 0u && cache[slot].key != key)
            slot = (slot + 1u) & (TL_PARAM_CACHE - 1u);
        if (cache[slot].key == 0u) {
            if (device->runtime.noc.read(device->runtime.noc.user, op->x, op->y, op->a0, words,
                                         sizeof(words)) != FT_TT_OK) {
                snprintf(op->function, sizeof(op->function), "?");
                continue;
            }
            cache[slot].key = key;
            tl_label_of(op->opcode, words, cache[slot].function, sizeof(cache[slot].function),
                        &cache[slot].tiles);
        }
        snprintf(op->function, sizeof(op->function), "%s", cache[slot].function);
        op->tiles = cache[slot].tiles;
    }
    free(cache);
}

static int tl_write_outputs(const pn_tt_tl_core *cores, const pn_tt_tl_join *join)
{
    pn_tt_tl_report_config config = { g_tl.hz, g_tl.control_host_seconds };
    char summary_path[600];
    FILE *tsv, *summary;
    int rc;

    snprintf(summary_path, sizeof(summary_path), "%s.summary.txt", g_tl.path);
    tsv = fopen(g_tl.path, "w");
    summary = fopen(summary_path, "w");
    if (!tsv || !summary) {
        fprintf(stderr, "pn_tt: TIMELINE cannot write %s / %s\n", g_tl.path, summary_path);
        if (tsv)
            fclose(tsv);
        if (summary)
            fclose(summary);
        return -1;
    }
    rc = pn_tt_tl_report_write(g_tl.ops, g_tl.op_count, join, cores, &config, tsv, summary);
    fclose(tsv);
    fclose(summary);
    if (rc == 0)
        rc = pn_tt_tl_report_write(g_tl.ops, g_tl.op_count, join, cores, &config, NULL, stderr);
    fprintf(stderr, "pn_tt: TIMELINE wrote %s and %s\n", g_tl.path, summary_path);
    return rc;
}

/** Control, disarm, read every core, join, report. One window a process. */
static void tl_window_end(pn_tt_device *device)
{
    pn_tt_tl_join_config config = { g_tl.arm, g_tl.hz, g_tl.align, 2.0, g_tl.uninstrumented };
    pn_tt_tl_core *cores = NULL;
    pn_tt_tl_join join;
    uint32_t i;

    tl_control(device);
    tl_write_arm(device, 0u, NULL);
    g_tl.state = TL_DONE;
    cores = calloc(g_tl.queue_count ? g_tl.queue_count : 1u, sizeof(*cores));
    if (!cores) {
        fprintf(stderr, "pn_tt: TIMELINE no memory for the read-back: no report\n");
        return;
    }
    for (i = 0; i < g_tl.queue_count; i++) {
        tl_read_core(device, &g_tl.queues[i], &cores[i]);
        cores[i].arm_host_seconds = g_tl.arm_host[i];
    }
    tl_resolve_labels(device);
    if (pn_tt_tl_join_run(g_tl.ops, g_tl.op_count, cores, g_tl.queue_count, &config, &join) !=
        0) {
        fprintf(stderr, "pn_tt: TIMELINE join failed (no memory): no report\n");
        free(cores);
        return;
    }
    if (g_tl.ops_dropped != 0u || g_tl.queues_dropped != 0u) {
        fprintf(stderr, "pn_tt: TIMELINE RED: %llu ops not logged, %u queues never armed\n",
                (unsigned long long)g_tl.ops_dropped, (unsigned)g_tl.queues_dropped);
        join.red += (uint32_t)(g_tl.ops_dropped != 0u) + (uint32_t)(g_tl.queues_dropped != 0u);
    }
    (void)tl_write_outputs(cores, &join);
    pn_tt_tl_join_free(&join);
    free(cores);
    free(g_tl.ops);
    g_tl.ops = NULL;
    g_tl.op_count = g_tl.op_capacity = 0u;
}

void pn_tt_timeline_boundary(pn_tt_device *device, const char *kind)
{
    if (!device || !tl_enabled() || g_tl.state == TL_DONE)
        return;
    g_tl.units_seen++;
    pn_tt_timeline_layer(PN_TT_TL_LAYER_PRE, '-');
    if (g_tl.state == TL_IDLE && g_tl.units_seen >= g_tl.from) {
        /* Armed only with the dispatch quiet: a write mid-stream or mid-replay would land in
         * the captured program instead of the card. A busy boundary moves the window on. */
        if (!pn_tt_dispatch_quiet()) {
            fprintf(stderr, "pn_tt: TIMELINE unit %u (%s) not quiet: the window moves on\n",
                    (unsigned)g_tl.units_seen, kind ? kind : "?");
            return;
        }
        g_tl.from = g_tl.units_seen;
        tl_arm(device);
        return;
    }
    if (g_tl.state != TL_ARMED)
        return;
    if (g_tl.units_seen >= g_tl.from + g_tl.count && pn_tt_dispatch_quiet()) {
        /* The host's view of the same units, boundary to boundary (the arm writes excluded):
         * what the host spends outside the card window is this minus the summary's wall. */
        const double host_ms = (tl_now() - g_tl.window_host_start) * 1e3;

        fprintf(stderr, "pn_tt: TIMELINE HOST window %.3f ms over %u unit(s), %.3f ms a unit\n",
                host_ms, (unsigned)(g_tl.units_seen - g_tl.from),
                host_ms / (double)(g_tl.units_seen - g_tl.from));
        tl_window_end(device);
        return;
    }
    g_tl.unit = g_tl.units_seen - g_tl.from;
}

void pn_tt_timeline_finish(pn_tt_device *device)
{
    if (!device || !tl_enabled() || g_tl.state != TL_ARMED)
        return;
    if (!pn_tt_dispatch_quiet()) {
        fprintf(stderr, "pn_tt: TIMELINE still armed at the end and the dispatch is busy: "
                        "no report\n");
        return;
    }
    tl_window_end(device);
}

#endif /* USE_TT */
