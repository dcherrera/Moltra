/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2027 David (Corey) Herrera */
/**
 * @file pn_tt_issue_census.c
 * @brief ISSUE CENSUS — see pn_tt_issue_census.h.
 * @status measurement only (pn_tt_issue_census.h).
 * @issues None
 * @todo None
 */
#include "pn_tt_issue_census.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tt/ft_tt_op_l1_layout.h"
#include "tt/ft_tt_queue.h"
#include "tt/kernels/resident_precondition_protocol.h"

#define IC_ACCESSORS 3u

static const char *const ic_class_name[PN_TT_IC_CLASSES] = {
    "q-head", "q-ring", "q-param", "q-gate", "q-other-w", "q-poll", "q-other-r",
    "l1-w", "l1-r", "dram-w", "dram-r"
};

static struct {
    int enabled; /* -1 unread */
    bool wrapped;
    ft_tt_noc_access *target[IC_ACCESSORS];
    ft_tt_noc_access original[IC_ACCESSORS];
    /* since the last fold */
    uint64_t calls[PN_TT_IC_CLASSES], bytes[PN_TT_IC_CLASSES];
    double seconds[PN_TT_IC_CLASSES];
    pn_tt_issue_census_table table;
} g_ic = { .enabled = -1 };

static double ic_now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

bool pn_tt_issue_census_enabled(void)
{
    if (g_ic.enabled < 0) {
        const char *env = getenv("PN_TT_ISSUE_CENSUS");

        g_ic.enabled = env && atoi(env) != 0;
    }
    return g_ic.enabled != 0;
}

unsigned pn_tt_issue_census_class(unsigned accessor, uint64_t addr, bool write)
{
    uint64_t offset;

    if (accessor == 2u)
        return write ? PN_TT_IC_DRAM_W : PN_TT_IC_DRAM_R;
    if (addr < FT_TT_OP_QUEUE_BASE || addr >= FT_TT_OP_QUEUE_BASE + 0x10000u)
        return write ? PN_TT_IC_L1_W : PN_TT_IC_L1_R;
    offset = addr - FT_TT_OP_QUEUE_BASE;
    if (!write) {
        if (offset >= 0x10u && offset < 0x40u)
            return PN_TT_IC_POLL;
        return PN_TT_IC_QOTHER_R;
    }
    if (offset == 8u)
        return PN_TT_IC_HEAD;
    if (offset >= 0x100u && offset < (uint64_t)kPreSidecarOffset)
        return PN_TT_IC_RING;
    if (offset >= (uint64_t)kPreSidecarOffset &&
        offset < (uint64_t)kPreSidecarOffset + 64u * (uint64_t)kPreEntryBytes)
        return PN_TT_IC_GATE;
    if (offset >= FT_TT_QUEUE_PARAM_CACHE_OVERFLOW_OFFSET && offset < 0xF000u)
        return PN_TT_IC_PARAM;
    return PN_TT_IC_QOTHER_W;
}

static void ic_book(unsigned cls, size_t bytes, double seconds)
{
    g_ic.calls[cls]++;
    g_ic.bytes[cls] += bytes;
    g_ic.seconds[cls] += seconds;
}

#define IC_WRAPPERS(index)                                                                     \
    static int ic_write_##index(void *user, uint16_t x, uint16_t y, uint64_t addr,              \
                                const void *src, size_t bytes)                                  \
    {                                                                                           \
        const double at = ic_now();                                                             \
        int rc_;                                                                                \
        (void)user;                                                                             \
        rc_ = g_ic.original[index].write(g_ic.original[index].user, x, y, addr, src, bytes);    \
        ic_book(pn_tt_issue_census_class(index, addr, true), bytes, ic_now() - at);            \
        return rc_;                                                                             \
    }                                                                                           \
    static int ic_read_##index(void *user, uint16_t x, uint16_t y, uint64_t addr, void *dst,    \
                               size_t bytes)                                                    \
    {                                                                                           \
        const double at = ic_now();                                                             \
        int rc_;                                                                                \
        (void)user;                                                                             \
        rc_ = g_ic.original[index].read(g_ic.original[index].user, x, y, addr, dst, bytes);     \
        ic_book(pn_tt_issue_census_class(index, addr, false), bytes, ic_now() - at);           \
        return rc_;                                                                             \
    }

IC_WRAPPERS(0)
IC_WRAPPERS(1)
IC_WRAPPERS(2)

int pn_tt_issue_census_wrap(ft_tt_noc_access *noc, ft_tt_noc_access *bulk_l1,
                            ft_tt_noc_access *bulk_dram)
{
    static int (*const writes[IC_ACCESSORS])(void *, uint16_t, uint16_t, uint64_t,
                                             const void *, size_t) = {
        ic_write_0, ic_write_1, ic_write_2
    };
    static int (*const reads[IC_ACCESSORS])(void *, uint16_t, uint16_t, uint64_t, void *,
                                            size_t) = { ic_read_0, ic_read_1, ic_read_2 };
    ft_tt_noc_access *const target[IC_ACCESSORS] = { noc, bulk_l1, bulk_dram };
    unsigned index;

    if (g_ic.wrapped)
        return -1;
    for (index = 0; index < IC_ACCESSORS; index++) {
        g_ic.target[index] = NULL;
        if (!target[index] || !target[index]->write || !target[index]->read)
            continue;
        g_ic.target[index] = target[index];
        g_ic.original[index] = *target[index];
        target[index]->write = writes[index];
        target[index]->read = reads[index];
    }
    g_ic.wrapped = true;
    return 0;
}

void pn_tt_issue_census_unwrap(void)
{
    unsigned index;

    if (!g_ic.wrapped)
        return;
    for (index = 0; index < IC_ACCESSORS; index++)
        if (g_ic.target[index])
            *g_ic.target[index] = g_ic.original[index];
    g_ic.wrapped = false;
}

void pn_tt_issue_census_fold(unsigned step)
{
    unsigned cls;

    if (step >= PN_TT_IC_STEPS)
        return;
    for (cls = 0; cls < PN_TT_IC_CLASSES; cls++) {
        g_ic.table.calls[step][cls] += g_ic.calls[cls];
        g_ic.table.bytes[step][cls] += g_ic.bytes[cls];
        g_ic.table.seconds[step][cls] += g_ic.seconds[cls];
    }
    memset(g_ic.calls, 0, sizeof(g_ic.calls));
    memset(g_ic.bytes, 0, sizeof(g_ic.bytes));
    memset(g_ic.seconds, 0, sizeof(g_ic.seconds));
}

void pn_tt_issue_census_reset(void)
{
    memset(&g_ic.table, 0, sizeof(g_ic.table));
    memset(g_ic.calls, 0, sizeof(g_ic.calls));
    memset(g_ic.bytes, 0, sizeof(g_ic.bytes));
    memset(g_ic.seconds, 0, sizeof(g_ic.seconds));
}

const pn_tt_issue_census_table *pn_tt_issue_census_table_get(void)
{
    return &g_ic.table;
}

static bool ic_is_write(unsigned cls)
{
    return cls == PN_TT_IC_HEAD || cls == PN_TT_IC_RING || cls == PN_TT_IC_PARAM ||
           cls == PN_TT_IC_GATE || cls == PN_TT_IC_QOTHER_W || cls == PN_TT_IC_L1_W ||
           cls == PN_TT_IC_DRAM_W;
}

void pn_tt_issue_census_report(const char *prefix, const char *const *names, unsigned n_steps,
                               const double *wall_s, double tokens)
{
    const pn_tt_issue_census_table *t = &g_ic.table;
    double sum_wall = 0.0, sum_w = 0.0, sum_p = 0.0, sum_r = 0.0;
    unsigned step, cls;

    if (tokens <= 0.0)
        return;
    if (n_steps > PN_TT_IC_STEPS)
        n_steps = PN_TT_IC_STEPS;
    fprintf(stderr, "%sms/token by step: wall | queue writes (descriptors) | polls | other reads | "
                    "host compute (wall - transport)\n", prefix);
    for (step = 0; step < n_steps; step++) {
        double w = 0.0, p = 0.0, r = 0.0, wall = wall_s ? wall_s[step] : 0.0;

        if (!names || !names[step])
            continue;
        for (cls = 0; cls < PN_TT_IC_CLASSES; cls++) {
            if (ic_is_write(cls))
                w += t->seconds[step][cls];
            else if (cls == PN_TT_IC_POLL)
                p += t->seconds[step][cls];
            else
                r += t->seconds[step][cls];
        }
        sum_wall += wall;
        sum_w += w;
        sum_p += p;
        sum_r += r;
        fprintf(stderr, "%s  %-28s %7.2f | %7.2f (%6.0f) | %7.2f | %6.2f | %7.2f\n", prefix,
                names[step], 1e3 * wall / tokens, 1e3 * w / tokens,
                (double)t->calls[step][PN_TT_IC_RING] / tokens, 1e3 * p / tokens, 1e3 * r / tokens,
                wall_s ? 1e3 * (wall - w - p - r) / tokens : 0.0);
    }
    fprintf(stderr, "%s  %-28s %7.2f | %7.2f | %7.2f | %6.2f | %7.2f\n", prefix, "sum", 1e3 * sum_wall / tokens,
            1e3 * sum_w / tokens, 1e3 * sum_p / tokens, 1e3 * sum_r / tokens,
            wall_s ? 1e3 * (sum_wall - sum_w - sum_p - sum_r) / tokens : 0.0);
    fprintf(stderr, "%sby class, a token: calls, KB, ms, us a call\n", prefix);
    for (cls = 0; cls < PN_TT_IC_CLASSES; cls++) {
        uint64_t calls = 0, bytes = 0;
        double s = 0.0;

        for (step = 0; step < PN_TT_IC_STEPS; step++) {
            calls += t->calls[step][cls];
            bytes += t->bytes[step][cls];
            s += t->seconds[step][cls];
        }
        if (calls)
            fprintf(stderr, "%s  %-10s %9.1f %9.1f %8.2f %7.3f\n", prefix, ic_class_name[cls],
                    (double)calls / tokens, (double)bytes / 1024.0 / tokens, 1e3 * s / tokens,
                    1e6 * s / (double)calls);
    }
}

#ifdef USE_TT
#include "pn_tt_device_internal.h"

int pn_tt_issue_census_arm(pn_tt_device *device)
{
    if (!device)
        return -1;
    return pn_tt_issue_census_wrap(&device->runtime.noc, &device->runtime.bulk_l1,
                                   &device->runtime.bulk_dram);
}
#endif /* USE_TT */
