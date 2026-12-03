/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline_join.c
 * @brief The card TIMELINE's join (see pn_tt_timeline_join.h).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#include "pn_tt_timeline_join.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** The log, sorted by (x, y, index), so a core's entries are one run and an index is a
 *  binary search. */
typedef struct {
    uint16_t x, y;
    uint32_t index;
    uint32_t op;
} tl_key;

static int tl_key_compare(const void *a, const void *b)
{
    const tl_key *ka = (const tl_key *)a;
    const tl_key *kb = (const tl_key *)b;

    if (ka->x != kb->x)
        return ka->x < kb->x ? -1 : 1;
    if (ka->y != kb->y)
        return ka->y < kb->y ? -1 : 1;
    if (ka->index != kb->index)
        return ka->index < kb->index ? -1 : 1;
    return ka->op < kb->op ? -1 : (ka->op > kb->op ? 1 : 0);
}

/** [begin, end) of core (x, y)'s run in the sorted keys. */
static void tl_core_run(const tl_key *keys, size_t count, uint16_t x, uint16_t y, size_t *begin,
                        size_t *end)
{
    size_t lo = 0, hi = count;

    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;

        if (keys[mid].x < x || (keys[mid].x == x && keys[mid].y < y))
            lo = mid + 1u;
        else
            hi = mid;
    }
    *begin = lo;
    hi = count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;

        if (keys[mid].x == x && keys[mid].y == y)
            lo = mid + 1u;
        else
            hi = mid;
    }
    *end = lo;
}

/** The op at `index` inside one core's run, or -1. */
static long tl_find(const tl_key *keys, size_t begin, size_t end, uint32_t index)
{
    while (begin < end) {
        size_t mid = begin + (end - begin) / 2u;

        if (keys[mid].index == index)
            return (long)keys[mid].op;
        if (keys[mid].index < index)
            begin = mid + 1u;
        else
            end = mid;
    }
    return -1;
}

/** Hash the log's tokens over [first, first + count) and require every index present once. */
static bool tl_hash_matches(const pn_tt_tl_op *ops, const tl_key *keys, size_t begin, size_t end,
                            uint32_t first, uint32_t count, uint32_t want)
{
    uint32_t hash = 0u;
    uint32_t k;

    for (k = 0; k < count; k++) {
        long op = tl_find(keys, begin, end, first + k);

        if (op < 0)
            return false;
        hash = pn_tt_tl_hash_step(hash, ops[op].token);
    }
    return hash == want;
}

/** The core's own clock reference: an ON stamp of this generation (BRISC's first), else the
 *  earliest recorded pickup. false when the core recorded nothing at all. */
static bool tl_core_anchor(const pn_tt_tl_core *core, const pn_tt_tl_core_check *check,
                           uint32_t arm, uint32_t *out_anchor, bool *out_on)
{
    unsigned p;
    bool have = false;
    uint32_t anchor = 0u;

    for (p = 0; p < PN_TT_TL_PROCESSORS; p++) {
        if (check->present[p] && core->header[p][PN_TT_TL_HDR_ON_GEN] == arm) {
            *out_anchor = core->header[p][PN_TT_TL_HDR_ON_CLOCK];
            *out_on = true;
            return true;
        }
    }
    for (p = 0; p < PN_TT_TL_PROCESSORS; p++) {
        if (check->recorded[p] == 0u)
            continue;
        /* Records are in pickup order, so slot 0 is the earliest; across the two processors
         * the earlier is the one the other is "after" by a small unsigned distance. */
        if (!have || (uint32_t)(anchor - core->records[p][0][0]) < 0x80000000u)
            anchor = core->records[p][0][0];
        have = true;
    }
    *out_anchor = anchor;
    *out_on = false;
    return have;
}

void pn_tt_tl_family_base(const char *family, char *out, size_t size)
{
    size_t n;

    if (!out || size == 0u)
        return;
    snprintf(out, size, "%s", family ? family : "?");
    n = strlen(out);
    if (n > 7u && strcmp(out + n - 7u, "-member") == 0) {
        out[n - 7u] = '\0';
        return;
    }
    /* "matmul m3": a trailing " m<digits>". */
    while (n > 0u && out[n - 1u] >= '0' && out[n - 1u] <= '9')
        n--;
    if (n >= 2u && n < strlen(out) && out[n - 1u] == 'm' && out[n - 2u] == ' ')
        out[n - 2u] = '\0';
}

/** `family` is a whole entry of the comma list `list`. */
static bool tl_listed(const char *list, const char *family)
{
    const size_t n = strlen(family);
    const char *at = list;

    while (at && *at) {
        const char *comma = strchr(at, ',');
        const size_t len = comma ? (size_t)(comma - at) : strlen(at);

        if (len == n && strncmp(at, family, n) == 0)
            return true;
        at = comma ? comma + 1 : NULL;
    }
    return false;
}

/** Every op logged on this core belongs to a family with no timeline build. */
static bool tl_core_has_no_build(const pn_tt_tl_op *ops, const tl_key *keys, size_t begin,
                                 size_t end, const char *list)
{
    size_t k;

    for (k = begin; k < end; k++) {
        char base[PN_TT_TL_NAME_BYTES];

        pn_tt_tl_family_base(ops[keys[k].op].family, base, sizeof(base));
        if (!tl_listed(list, base))
            return false;
    }
    return end > begin;
}

/** Header checks for one core; fills `check` except the clock fields. */
static void tl_check_core(const pn_tt_tl_op *ops, const tl_key *keys, size_t begin, size_t end,
                          const pn_tt_tl_core *core, uint32_t arm, const char *no_build,
                          pn_tt_tl_core_check *check)
{
    unsigned p;
    unsigned present = 0;

    check->expected = (uint32_t)(end - begin);
    if (!core->read_ok) {
        check->unread = true;
        check->red += check->expected > 0u ? 1u : 0u;
        return;
    }
    for (p = 0; p < PN_TT_TL_PROCESSORS; p++) {
        const uint32_t *h = core->header[p];

        check->present[p] = core->read_ok && h[PN_TT_TL_HDR_MAGIC] == PN_TT_TL_MAGIC;
        if (!check->present[p])
            continue;
        present++;
        check->armed[p] = h[PN_TT_TL_HDR_GEN] == arm;
        check->count[p] = check->armed[p] ? h[PN_TT_TL_HDR_COUNT] : 0u;
        check->first[p] = h[PN_TT_TL_HDR_FIRST];
        check->breaks[p] = check->armed[p] ? h[PN_TT_TL_HDR_BREAKS] : 0u;
        check->recorded[p] =
            core->recorded[p] < check->count[p] ? core->recorded[p] : check->count[p];
        if (check->armed[p] && core->stream_bad[p])
            check->red++;
        /* A processor that ran and saw work must account for exactly the log's descriptors,
         * and only a count that agrees is worth hashing (a wild count would walk 2^32). */
        if (check->expected > 0u && !check->armed[p])
            check->red++;
        check->hash_ok[p] = !check->armed[p];
        if (check->armed[p] && check->count[p] != check->expected)
            check->red++;
        else if (check->armed[p]) {
            check->hash_ok[p] = tl_hash_matches(ops, keys, begin, end, check->first[p],
                                                check->count[p], h[PN_TT_TL_HDR_HASH]);
            if (!check->hash_ok[p])
                check->red++;
        }
        if (check->breaks[p] != 0u)
            check->red++;
    }
    /* No image on either processor: a core this build does not instrument (the puller), not
     * a broken join. Whether ANY core carries the image is judged over all of them. */
    if (check->expected > 0u && present == 0u) {
        if (tl_core_has_no_build(ops, keys, begin, end, no_build)) {
            check->uninstrumented = true;
        } else {
            check->missing_image = true;
            check->red++;
        }
    }
}

/** Turn one processor's records into row stamps; counts records no log entry claims. */
static void tl_join_records(const tl_key *keys, size_t begin, size_t end,
                            const pn_tt_tl_core *core, uint32_t core_index, unsigned p,
                            uint32_t anchor, int64_t offset, pn_tt_tl_core_check *check,
                            pn_tt_tl_row *rows)
{
    uint32_t k;

    for (k = 0; k < check->recorded[p]; k++) {
        const uint32_t *record = core->records[p][k];
        long op = tl_find(keys, begin, end, check->first[p] + k);
        pn_tt_tl_stamps *s;
        uint32_t ticks = 0u;

        if (op < 0) {
            check->unjoined[p]++;
            continue;
        }
        rows[op].core = core_index;
        s = &rows[op].p[p];
        s->have = true;
        s->pickup = offset + (int64_t)(uint32_t)(record[0] - anchor);
        s->first_ok = pn_tt_tl_decode(record[1] & 0xFFFFu, &ticks);
        s->first = s->pickup + (s->first_ok ? (int64_t)ticks : 0);
        s->end_ok = pn_tt_tl_decode(record[1] >> 16, &ticks);
        s->end = s->pickup + (s->end_ok ? (int64_t)ticks : 0);
    }
    if (check->unjoined[p] != 0u)
        check->red++;
}

/** The last DELAY of the window, kept whole in the header: fills the control's stamps when
 *  the stream had no room for it, so the negative control is never lost. */
static void tl_rescue_delay(const tl_key *keys, size_t begin, size_t end,
                            const pn_tt_tl_core *core, uint32_t core_index, unsigned p,
                            uint32_t arm, uint32_t anchor, int64_t offset, pn_tt_tl_row *rows,
                            pn_tt_tl_join *out)
{
    const uint32_t *h = core->header[p];
    pn_tt_tl_stamps *s;
    uint32_t ticks = 0u;
    long op;

    if (h[PN_TT_TL_HDR_DELAY_GEN] != arm)
        return;
    op = tl_find(keys, begin, end, h[PN_TT_TL_HDR_DELAY_INDEX]);
    if (op < 0 || rows[op].p[p].have)
        return;
    rows[op].core = core_index;
    s = &rows[op].p[p];
    s->have = true;
    s->pickup = offset + (int64_t)(uint32_t)(h[PN_TT_TL_HDR_DELAY_PICKUP] - anchor);
    s->first_ok = pn_tt_tl_decode(h[PN_TT_TL_HDR_DELAY_CODES] & 0xFFFFu, &ticks);
    s->first = s->pickup + (s->first_ok ? (int64_t)ticks : 0);
    s->end_ok = pn_tt_tl_decode(h[PN_TT_TL_HDR_DELAY_CODES] >> 16, &ticks);
    s->end = s->pickup + (s->end_ok ? (int64_t)ticks : 0);
    out->delay_rescued++;
}

/** Per-core anchors, the raw/broadcast offsets and the skew estimate. */
static void tl_align(const pn_tt_tl_core *cores, size_t core_count,
                     const pn_tt_tl_join_config *config, bool *have, uint32_t *anchors,
                     int64_t *offsets, pn_tt_tl_join *out)
{
    size_t c, reference = core_count;

    for (c = 0; c < core_count; c++) {
        bool on = false;

        have[c] = tl_core_anchor(&cores[c], &out->checks[c], config->arm, &anchors[c], &on);
        out->checks[c].anchored = on;
        if (on && reference == core_count)
            reference = c;
    }
    if (reference == core_count)
        for (c = 0; c < core_count; c++)
            if (have[c]) {
                reference = c;
                break;
            }
    for (c = 0; c < core_count && reference < core_count; c++) {
        pn_tt_tl_core_check *check = &out->checks[c];
        double spacing;

        if (!have[c])
            continue;
        check->raw_offset = (int64_t)(int32_t)(anchors[c] - anchors[reference]);
        spacing = (cores[c].arm_host_seconds - cores[reference].arm_host_seconds) *
                  config->ticks_per_second;
        if (check->anchored && out->checks[reference].anchored) {
            double skew = ((double)check->raw_offset - spacing) / config->ticks_per_second * 1e6;

            check->skew_us = skew;
            out->anchored_cores++;
            if ((skew < 0.0 ? -skew : skew) > out->skew_max_us)
                out->skew_max_us = skew < 0.0 ? -skew : skew;
        }
    }
    out->broadcast_aligned =
        config->align == PN_TT_TL_ALIGN_BROADCAST ||
        (config->align == PN_TT_TL_ALIGN_AUTO && out->skew_max_us > config->auto_threshold_us);
    for (c = 0; c < core_count && reference < core_count; c++) {
        const bool broadcast = out->broadcast_aligned && out->checks[c].anchored;

        offsets[c] = broadcast ? (int64_t)((cores[c].arm_host_seconds -
                                            cores[reference].arm_host_seconds) *
                                           config->ticks_per_second)
                               : out->checks[c].raw_offset;
    }
}

/** Move the window origin to the earliest stamp. */
static void tl_rebase(pn_tt_tl_join *out)
{
    int64_t origin = 0;
    bool any = false;
    size_t i;
    unsigned p;

    for (i = 0; i < out->row_count; i++)
        for (p = 0; p < PN_TT_TL_PROCESSORS; p++)
            if (out->rows[i].p[p].have && (!any || out->rows[i].p[p].pickup < origin)) {
                origin = out->rows[i].p[p].pickup;
                any = true;
            }
    for (i = 0; i < out->row_count; i++)
        for (p = 0; p < PN_TT_TL_PROCESSORS; p++)
            if (out->rows[i].p[p].have) {
                out->rows[i].p[p].pickup -= origin;
                out->rows[i].p[p].first -= origin;
                out->rows[i].p[p].end -= origin;
            }
}

int pn_tt_tl_join_run(const pn_tt_tl_op *ops, size_t op_count, const pn_tt_tl_core *cores,
                      size_t core_count, const pn_tt_tl_join_config *config,
                      pn_tt_tl_join *out)
{
    tl_key *keys = NULL;
    uint32_t *anchors = NULL;
    int64_t *offsets = NULL;
    bool *have = NULL;
    size_t i, c;

    if (!out)
        return -1;
    memset(out, 0, sizeof(*out));
    if ((!ops && op_count) || (!cores && core_count) || !config ||
        config->ticks_per_second <= 0.0)
        return -1;
    keys = calloc(op_count ? op_count : 1u, sizeof(*keys));
    out->rows = calloc(op_count ? op_count : 1u, sizeof(*out->rows));
    out->checks = calloc(core_count ? core_count : 1u, sizeof(*out->checks));
    anchors = calloc(core_count ? core_count : 1u, sizeof(*anchors));
    offsets = calloc(core_count ? core_count : 1u, sizeof(*offsets));
    have = calloc(core_count ? core_count : 1u, sizeof(*have));
    if (!keys || !out->rows || !out->checks || !anchors || !offsets || !have) {
        free(keys);
        free(anchors);
        free(offsets);
        free(have);
        pn_tt_tl_join_free(out);
        return -1;
    }
    out->row_count = op_count;
    out->core_count = core_count;
    for (i = 0; i < op_count; i++) {
        keys[i].x = ops[i].x;
        keys[i].y = ops[i].y;
        keys[i].index = ops[i].index;
        keys[i].op = (uint32_t)i;
        out->rows[i].core = UINT32_MAX;
    }
    qsort(keys, op_count, sizeof(*keys), tl_key_compare);
    for (c = 0; c < core_count; c++) {
        size_t begin, end;

        tl_core_run(keys, op_count, cores[c].x, cores[c].y, &begin, &end);
        tl_check_core(ops, keys, begin, end, &cores[c], config->arm,
                      config->uninstrumented_families ? config->uninstrumented_families
                                                      : PN_TT_TL_UNINSTRUMENTED_DEFAULT,
                      &out->checks[c]);
    }
    tl_align(cores, core_count, config, have, anchors, offsets, out);
    for (c = 0; c < core_count; c++) {
        pn_tt_tl_core_check *check = &out->checks[c];
        size_t begin, end;
        unsigned p;

        tl_core_run(keys, op_count, cores[c].x, cores[c].y, &begin, &end);
        for (p = 0; p < PN_TT_TL_PROCESSORS; p++) {
            if (!check->present[p] || !check->armed[p])
                continue;
            tl_join_records(keys, begin, end, &cores[c], (uint32_t)c, p, anchors[c], offsets[c],
                            check, out->rows);
            tl_rescue_delay(keys, begin, end, &cores[c], (uint32_t)c, p, config->arm,
                            anchors[c], offsets[c], out->rows, out);
            out->overflow += check->count[p] - check->recorded[p];
        }
        out->red += check->red;
        if (check->uninstrumented) {
            out->uninstrumented_cores++;
            out->uninstrumented_ops += check->expected;
        }
    }
    for (i = 0; i < op_count; i++)
        if (!out->rows[i].p[PN_TT_TL_BRISC].have && !out->rows[i].p[PN_TT_TL_NCRISC].have)
            out->ops_without_record++;
    tl_rebase(out);
    free(keys);
    free(anchors);
    free(offsets);
    free(have);
    return 0;
}

void pn_tt_tl_join_free(pn_tt_tl_join *join)
{
    if (!join)
        return;
    free(join->rows);
    free(join->checks);
    memset(join, 0, sizeof(*join));
}
