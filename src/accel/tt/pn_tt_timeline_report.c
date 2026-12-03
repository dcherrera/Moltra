/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file pn_tt_timeline_report.c
 * @brief The card TIMELINE's arithmetic and outputs (see pn_tt_timeline_report.h).
 *
 * @status Complete.
 * @issues None
 * @todo None
 */
#include "pn_tt_timeline_report.h"

#include <stdlib.h>
#include <string.h>

#define TL_MAX_GROUPS 512u          /* distinct families / op names in one summary table */
#define TL_GROUP_LOOKBACK 256u      /* instances searched for a matching group sequence */

static const char *const tl_interval_name[PN_TT_TL_INTERVALS] = {
    "wake", "startup", "input", "first_out", "tail", "post", "total"
};

static int tl_double_compare(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;

    return x < y ? -1 : (x > y ? 1 : 0);
}

pn_tt_tl_stats pn_tt_tl_stats_of(double *values, size_t n)
{
    pn_tt_tl_stats stats = { 0 };
    double sum = 0.0;
    size_t i;

    if (!values || n == 0u)
        return stats;
    qsort(values, n, sizeof(*values), tl_double_compare);
    for (i = 0; i < n; i++)
        sum += values[i];
    stats.n = n;
    stats.mean = sum / (double)n;
    /* Nearest rank: the smallest value with at least q of the sample at or below it. */
    stats.p50 = values[(n + 1u) / 2u - 1u];
    stats.p90 = values[(9u * n + 9u) / 10u - 1u];
    return stats;
}

pn_tt_tl_intervals pn_tt_tl_intervals_of(const pn_tt_tl_row *row, double ticks_per_second)
{
    pn_tt_tl_intervals out;
    const pn_tt_tl_stamps *b, *w;
    const double us = 1e6 / ticks_per_second;
    int64_t start = 0, end = 0;
    bool have_start = false, have_end = false;

    memset(&out, 0, sizeof(out));
    if (!row || ticks_per_second <= 0.0)
        return out;
    b = &row->p[PN_TT_TL_BRISC];
    w = &row->p[PN_TT_TL_NCRISC];
#define TL_SET(which, cond, value)                                                            \
    do {                                                                                      \
        if (cond) {                                                                           \
            out.us[which] = (double)(value) * us;                                             \
            out.ok[which] = true;                                                             \
        }                                                                                     \
    } while (0)
    TL_SET(PN_TT_TL_WAKE, b->have && w->have, w->pickup - b->pickup);
    TL_SET(PN_TT_TL_STARTUP, b->have && b->first_ok, b->first - b->pickup);
    TL_SET(PN_TT_TL_INPUT, b->first_ok && b->end_ok, b->end - b->first);
    TL_SET(PN_TT_TL_FIRST_OUT, b->first_ok && w->first_ok, w->first - b->first);
    TL_SET(PN_TT_TL_TAIL, b->end_ok && w->end_ok, w->end - b->end);
    TL_SET(PN_TT_TL_POST, w->first_ok && w->end_ok, w->end - w->first);
#undef TL_SET
    if (b->have) {
        start = b->pickup;
        have_start = true;
    }
    if (w->have && (!have_start || w->pickup < start)) {
        start = w->pickup;
        have_start = true;
    }
    if (b->have && b->end_ok) {
        end = b->end;
        have_end = true;
    }
    if (w->have && w->end_ok && (!have_end || w->end > end)) {
        end = w->end;
        have_end = true;
    }
    if (have_start && have_end) {
        out.timed = true;
        out.start_us = (double)start * us;
        out.end_us = (double)end * us;
        out.us[PN_TT_TL_TOTAL] = out.end_us - out.start_us;
        out.ok[PN_TT_TL_TOTAL] = true;
    }
    return out;
}

/** Two log entries belong to one consecutive (non-group) instance. */
static bool tl_same_plain_op(const pn_tt_tl_op *a, const pn_tt_tl_op *b, const char *base_a,
                             const char *base_b)
{
    return a->group_sequence == 0u && b->group_sequence == 0u && strcmp(base_a, base_b) == 0 &&
           a->opcode == b->opcode && strcmp(a->function, b->function) == 0 &&
           a->layer == b->layer && a->unit == b->unit && strcmp(a->phase, b->phase) == 0;
}

/** The instance an op joins, or -1 for a new one. */
static long tl_instance_for(const pn_tt_tl_op *ops, const char (*bases)[PN_TT_TL_NAME_BYTES],
                            size_t i, const pn_tt_tl_instance *instances, size_t count,
                            const uint32_t *instance_of)
{
    size_t k;

    if (ops[i].group_sequence != 0u) {
        for (k = count; k > 0u && count - k < TL_GROUP_LOOKBACK; k--) {
            const pn_tt_tl_op *head = &ops[instances[k - 1u].first_op];

            if (head->group_sequence == ops[i].group_sequence && head->unit == ops[i].unit &&
                strcmp(bases[instances[k - 1u].first_op], bases[i]) == 0)
                return (long)(k - 1u);
        }
        return -1;
    }
    if (i > 0u && tl_same_plain_op(&ops[i - 1u], &ops[i], bases[i - 1u], bases[i]))
        return (long)instance_of[i - 1u];
    return -1;
}

/** k in family/function#k: earlier instances of the same name in the same unit and layer. */
static uint32_t tl_occurrence(const pn_tt_tl_op *ops, const char (*bases)[PN_TT_TL_NAME_BYTES],
                              const pn_tt_tl_instance *instances, size_t count, size_t op)
{
    uint32_t seen = 0u;
    size_t k;

    for (k = count; k > 0u; k--) {
        const pn_tt_tl_op *head = &ops[instances[k - 1u].first_op];

        if (head->unit != ops[op].unit || head->layer != ops[op].layer)
            break;
        if (strcmp(bases[instances[k - 1u].first_op], bases[op]) == 0 &&
            strcmp(head->function, ops[op].function) == 0)
            seen++;
    }
    return seen + 1u;
}

size_t pn_tt_tl_instances(const pn_tt_tl_op *ops, size_t op_count, const pn_tt_tl_join *join,
                          double ticks_per_second, pn_tt_tl_instance **out_instances,
                          uint32_t **out_instance_of)
{
    pn_tt_tl_instance *instances = NULL;
    uint32_t *instance_of = NULL;
    char (*bases)[PN_TT_TL_NAME_BYTES] = NULL;
    size_t count = 0, i;

    if (out_instances)
        *out_instances = NULL;
    if (out_instance_of)
        *out_instance_of = NULL;
    if (!ops || op_count == 0u || !join || join->row_count != op_count || !out_instances ||
        !out_instance_of)
        return 0;
    instances = calloc(op_count, sizeof(*instances));
    instance_of = calloc(op_count, sizeof(*instance_of));
    bases = calloc(op_count, sizeof(*bases));
    if (!instances || !instance_of || !bases) {
        free(instances);
        free(instance_of);
        free(bases);
        return 0;
    }
    for (i = 0; i < op_count; i++)
        pn_tt_tl_family_base(ops[i].family, bases[i], sizeof(bases[i]));
    for (i = 0; i < op_count; i++) {
        long k = tl_instance_for(ops, (const char (*)[PN_TT_TL_NAME_BYTES])bases, i, instances,
                                 count, instance_of);
        pn_tt_tl_intervals iv = pn_tt_tl_intervals_of(&join->rows[i], ticks_per_second);
        pn_tt_tl_instance *in;

        if (k < 0) {
            in = &instances[count];
            in->first_op = (uint32_t)i;
            in->occurrence =
                tl_occurrence(ops, (const char (*)[PN_TT_TL_NAME_BYTES])bases, instances, count, i);
            k = (long)count++;
        }
        in = &instances[k];
        instance_of[i] = (uint32_t)k;
        in->ops++;
        if (!iv.timed)
            continue;
        if (in->timed == 0u || iv.start_us < in->start_us)
            in->start_us = iv.start_us;
        if (in->timed == 0u || iv.end_us > in->end_us)
            in->end_us = iv.end_us;
        in->timed++;
    }
    for (i = 0; i + 1u < count; i++) {
        pn_tt_tl_instance *in = &instances[i], *next = &instances[i + 1u];

        if (in->timed && next->timed && ops[in->first_op].unit == ops[next->first_op].unit) {
            in->has_next = true;
            in->gap_next_us = next->start_us - in->end_us;
        }
    }
    free(bases);
    *out_instances = instances;
    *out_instance_of = instance_of;
    return count;
}

pn_tt_tl_control pn_tt_tl_control_check(const pn_tt_tl_op *ops, size_t op_count,
                                        const pn_tt_tl_join *join, double ticks_per_second,
                                        double host_seconds)
{
    pn_tt_tl_control control;
    size_t i;

    memset(&control, 0, sizeof(control));
    if (!ops || !join || join->row_count != op_count || ticks_per_second <= 0.0)
        return control;
    for (i = 0; i < op_count; i++) {
        const pn_tt_tl_stamps *b = &join->rows[i].p[PN_TT_TL_BRISC];
        const double us = 1e6 / ticks_per_second;

        if (ops[i].layer != PN_TT_TL_LAYER_CONTROL)
            continue;
        control.requested_us = (double)ops[i].a0 * us;
        control.host_us = host_seconds * 1e6;
        if (!b->have || !b->end_ok)
            return control;
        control.found = true;
        control.card_us = (double)(b->end - b->pickup) * us;
        /* The delay spins exactly a0 ticks; pickup -> end adds only the loop's entry and the
         * return to the wait (well under a microsecond). The end code's 12-bit mantissa
         * truncates by up to 1/4096 above 8192 ticks, hence the relative slack. */
        control.card_ok =
            control.card_us >= control.requested_us * (1.0 - 1.0 / 2048.0) &&
            control.card_us <= control.requested_us * (1.0 + 1.0 / 2048.0) + 3.0;
        /* The host's stopwatch spans stage + publish + await: never shorter than the card's
         * own measure by more than the clock-rate tolerance, never longer by more than the
         * link. A wrong tick rate (the 1.35 GHz assumption) fails one side or the other. */
        control.host_ok = host_seconds > 0.0 && control.host_us >= control.card_us * 0.98 &&
                          control.host_us <= control.card_us * 1.02 + 300.0;
        return control;
    }
    return control;
}

/** Sum of the union of [start, end] spans (sorted in place by start). */
static double tl_union(double (*spans)[2], size_t n)
{
    double total = 0.0, s, e;
    size_t i;

    if (n == 0u)
        return 0.0;
    qsort(spans, n, sizeof(*spans), tl_double_compare);
    s = spans[0][0];
    e = spans[0][1];
    for (i = 1; i < n; i++) {
        if (spans[i][0] > e) {
            total += e - s;
            s = spans[i][0];
            e = spans[i][1];
        } else if (spans[i][1] > e) {
            e = spans[i][1];
        }
    }
    return total + (e - s);
}

/* ---- outputs ---- */

static void tl_layer_label(const pn_tt_tl_op *op, char *out, size_t size)
{
    switch (op->layer) {
    case PN_TT_TL_LAYER_PRE: snprintf(out, size, "pre"); break;
    case PN_TT_TL_LAYER_HEAD: snprintf(out, size, "head"); break;
    case PN_TT_TL_LAYER_MTP: snprintf(out, size, "mtp"); break;
    case PN_TT_TL_LAYER_CONTROL: snprintf(out, size, "control"); break;
    default: snprintf(out, size, "%d", (int)op->layer); break;
    }
}

/** family/function#k@kind of an instance. */
static void tl_op_name(const pn_tt_tl_op *ops, const pn_tt_tl_instance *in, char *out,
                       size_t size)
{
    const pn_tt_tl_op *head = &ops[in->first_op];
    char base[PN_TT_TL_NAME_BYTES];

    pn_tt_tl_family_base(head->family, base, sizeof(base));
    snprintf(out, size, "%s/%s#%u@%c", base, head->function, (unsigned)in->occurrence,
             head->layer_kind ? head->layer_kind : '-');
}

static void tl_tsv_time(FILE *f, bool ok, double value)
{
    if (ok)
        fprintf(f, "\t%.3f", value);
    else
        fputs("\t-", f);
}

static void tl_write_tsv(FILE *f, const pn_tt_tl_op *ops, size_t op_count,
                         const pn_tt_tl_join *join, const pn_tt_tl_instance *instances,
                         const uint32_t *instance_of, double hz)
{
    const double us = 1e6 / hz;
    size_t i;
    unsigned v;

    fputs("unit\tphase\tlayer\tkind\tfamily\top\tfunction\topcode\ttiles\tx\ty\tindex\tseq\t"
          "instance\tT0\tT1\tT2\tT5\tT3\tT4", f);
    for (v = 0; v < PN_TT_TL_INTERVALS; v++)
        fprintf(f, "\t%s", tl_interval_name[v]);
    fputs("\tinstance_us\tgap_next_us\n", f);
    for (i = 0; i < op_count; i++) {
        const pn_tt_tl_instance *in = &instances[instance_of[i]];
        const pn_tt_tl_op *head = &ops[in->first_op];
        const pn_tt_tl_stamps *b = &join->rows[i].p[PN_TT_TL_BRISC];
        const pn_tt_tl_stamps *w = &join->rows[i].p[PN_TT_TL_NCRISC];
        pn_tt_tl_intervals iv = pn_tt_tl_intervals_of(&join->rows[i], hz);
        char layer[16], name[96];

        tl_layer_label(head, layer, sizeof(layer));
        tl_op_name(ops, in, name, sizeof(name));
        fprintf(f, "%u\t%s\t%s\t%c\t%s\t%s\t%s\t0x%02x\t%u\t%u\t%u\t%u\t%u\t%u",
                (unsigned)ops[i].unit, ops[i].phase, layer, head->layer_kind ? head->layer_kind : '-', ops[i].family,
                name, ops[i].function, (unsigned)ops[i].opcode, (unsigned)ops[i].tiles,
                (unsigned)ops[i].x, (unsigned)ops[i].y, (unsigned)ops[i].index,
                (unsigned)ops[i].seq, (unsigned)instance_of[i]);
        tl_tsv_time(f, b->have, (double)b->pickup * us);
        tl_tsv_time(f, b->first_ok, (double)b->first * us);
        tl_tsv_time(f, b->have && b->end_ok, (double)b->end * us);
        tl_tsv_time(f, w->have, (double)w->pickup * us);
        tl_tsv_time(f, w->first_ok, (double)w->first * us);
        tl_tsv_time(f, w->have && w->end_ok, (double)w->end * us);
        for (v = 0; v < PN_TT_TL_INTERVALS; v++)
            tl_tsv_time(f, iv.ok[v], iv.us[v]);
        tl_tsv_time(f, in->timed != 0u, in->end_us - in->start_us);
        tl_tsv_time(f, in->has_next, in->gap_next_us);
        fputc('\n', f);
    }
}

/** Distinct strings, first-sight order; the index of `name` (added when absent), or -1. */
static long tl_group_index(char (*names)[96], size_t *count, const char *name)
{
    size_t i;

    for (i = 0; i < *count; i++)
        if (strcmp(names[i], name) == 0)
            return (long)i;
    if (*count == TL_MAX_GROUPS)
        return -1;
    snprintf(names[*count], sizeof(names[*count]), "%s", name);
    return (long)(*count)++;
}

static void tl_stats_cell(FILE *f, double *values, size_t n)
{
    pn_tt_tl_stats st = pn_tt_tl_stats_of(values, n);

    if (st.n == 0u)
        fprintf(f, " %26s", "-");
    else
        fprintf(f, " %8.2f/%8.2f/%8.2f", st.mean, st.p50, st.p90);
}

/** Per family: descriptor counts, interval stats, and busy (union of its instances) a unit. */
static int tl_family_table(FILE *f, const pn_tt_tl_op *ops, size_t op_count,
                           const pn_tt_tl_intervals *ivs, const pn_tt_tl_instance *instances,
                           size_t instance_count, uint32_t units)
{
    char (*names)[96] = calloc(TL_MAX_GROUPS, sizeof(*names));
    double *values = calloc(op_count ? op_count : 1u, sizeof(*values));
    double (*spans)[2] = calloc(instance_count ? instance_count : 1u, sizeof(*spans));
    size_t families = 0, g, i;
    unsigned v;

    if (!names || !values || !spans) {
        free(names);
        free(values);
        free(spans);
        return -1;
    }
    for (i = 0; i < op_count; i++) {
        char base[PN_TT_TL_NAME_BYTES];

        pn_tt_tl_family_base(ops[i].family, base, sizeof(base));
        (void)tl_group_index(names, &families, base);
    }
    fprintf(f, "\nPER FAMILY (us, mean/p50/p90 over descriptors; busy = union of its op "
               "instances, ms per unit)\n%-14s %6s %9s", "family", "desc", "busy_ms");
    for (v = 0; v < PN_TT_TL_INTERVALS; v++)
        fprintf(f, " %26s", tl_interval_name[v]);
    fputc('\n', f);
    for (g = 0; g < families; g++) {
        size_t n = 0, s = 0;

        for (i = 0; i < instance_count; i++) {
            char base[PN_TT_TL_NAME_BYTES];

            pn_tt_tl_family_base(ops[instances[i].first_op].family, base, sizeof(base));
            if (instances[i].timed && strcmp(base, names[g]) == 0) {
                spans[s][0] = instances[i].start_us;
                spans[s++][1] = instances[i].end_us;
            }
        }
        for (i = 0; i < op_count; i++) {
            char base[PN_TT_TL_NAME_BYTES];

            pn_tt_tl_family_base(ops[i].family, base, sizeof(base));
            n += strcmp(base, names[g]) == 0;
        }
        fprintf(f, "%-14s %6zu %9.3f", names[g], n, tl_union(spans, s) / 1e3 / (double)units);
        for (v = 0; v < PN_TT_TL_INTERVALS; v++) {
            size_t m = 0;

            for (i = 0; i < op_count; i++) {
                char base[PN_TT_TL_NAME_BYTES];

                pn_tt_tl_family_base(ops[i].family, base, sizeof(base));
                if (strcmp(base, names[g]) == 0 && ivs[i].ok[v])
                    values[m++] = ivs[i].us[v];
            }
            tl_stats_cell(f, values, m);
        }
        fputc('\n', f);
    }
    free(names);
    free(values);
    free(spans);
    return 0;
}

/** Per op name: instance span and gap to the next op, and the descriptors' interval p50s. */
static int tl_op_table(FILE *f, const pn_tt_tl_op *ops, size_t op_count,
                       const pn_tt_tl_intervals *ivs, const pn_tt_tl_instance *instances,
                       size_t instance_count, const uint32_t *instance_of)
{
    char (*names)[96] = calloc(TL_MAX_GROUPS, sizeof(*names));
    long *group_of = calloc(instance_count ? instance_count : 1u, sizeof(*group_of));
    double *values = calloc((op_count > instance_count ? op_count : instance_count) + 1u,
                            sizeof(*values));
    size_t groups = 0, g, i;
    unsigned v;

    if (!names || !group_of || !values) {
        free(names);
        free(group_of);
        free(values);
        return -1;
    }
    for (i = 0; i < instance_count; i++) {
        char name[96];

        tl_op_name(ops, &instances[i], name, sizeof(name));
        group_of[i] = tl_group_index(names, &groups, name);
    }
    fprintf(f, "\nPER OP (instances across layers; span and gap_next in us, mean/p50/p90; "
               "descriptor intervals p50)\n%-34s %5s %26s %26s", "op", "inst", "span", "gap_next");
    for (v = PN_TT_TL_STARTUP; v < PN_TT_TL_TOTAL; v++)
        fprintf(f, " %9s", tl_interval_name[v]);
    fputc('\n', f);
    for (g = 0; g < groups; g++) {
        size_t m = 0;

        fprintf(f, "%-34s", names[g]);
        for (i = 0; i < instance_count; i++)
            if (group_of[i] == (long)g && instances[i].timed)
                values[m++] = instances[i].end_us - instances[i].start_us;
        fprintf(f, " %5zu", m);
        tl_stats_cell(f, values, m);
        m = 0;
        for (i = 0; i < instance_count; i++)
            if (group_of[i] == (long)g && instances[i].has_next)
                values[m++] = instances[i].gap_next_us;
        tl_stats_cell(f, values, m);
        for (v = PN_TT_TL_STARTUP; v < PN_TT_TL_TOTAL; v++) {
            pn_tt_tl_stats st;

            m = 0;
            for (i = 0; i < op_count; i++)
                if (group_of[instance_of[i]] == (long)g && ivs[i].ok[v])
                    values[m++] = ivs[i].us[v];
            st = pn_tt_tl_stats_of(values, m);
            if (st.n)
                fprintf(f, " %9.2f", st.p50);
            else
                fprintf(f, " %9s", "-");
        }
        fputc('\n', f);
    }
    if (groups == TL_MAX_GROUPS)
        fprintf(f, "(op table full at %u names: later names not shown)\n", TL_MAX_GROUPS);
    free(names);
    free(group_of);
    free(values);
    return 0;
}

/** Per unit: wall, card busy (union of op instances), idle, sum of positive gaps. */
static int tl_unit_table(FILE *f, const pn_tt_tl_op *ops, const pn_tt_tl_instance *instances,
                         size_t instance_count, uint32_t units)
{
    double (*spans)[2] = calloc(instance_count ? instance_count : 1u, sizeof(*spans));
    uint32_t u;
    size_t i;

    if (!spans)
        return -1;
    fprintf(f, "\nPER UNIT (ms)\n%-5s %-18s %9s %9s %9s %11s %6s\n", "unit", "phases", "wall",
            "busy", "idle", "gaps_sum", "ops");
    for (u = 0; u < units; u++) {
        double lo = 0.0, hi = 0.0, gaps = 0.0, busy;
        size_t s = 0, count = 0;
        char phases[64] = "";

        for (i = 0; i < instance_count; i++) {
            const pn_tt_tl_op *head = &ops[instances[i].first_op];

            if (head->unit != u)
                continue;
            count++;
            if (!strstr(phases, head->phase)) {
                const size_t len = strlen(phases);

                snprintf(phases + len, sizeof(phases) - len, "%s%s", len ? "+" : "",
                         head->phase);
            }
            if (!instances[i].timed)
                continue;
            if (s == 0u || instances[i].start_us < lo)
                lo = instances[i].start_us;
            if (s == 0u || instances[i].end_us > hi)
                hi = instances[i].end_us;
            spans[s][0] = instances[i].start_us;
            spans[s++][1] = instances[i].end_us;
            if (instances[i].has_next && instances[i].gap_next_us > 0.0)
                gaps += instances[i].gap_next_us;
        }
        busy = tl_union(spans, s);
        fprintf(f, "%-5u %-18s %9.3f %9.3f %9.3f %11.3f %6zu\n", (unsigned)u, phases,
                (hi - lo) / 1e3, busy / 1e3, (hi - lo - busy) / 1e3, gaps / 1e3, count);
    }
    free(spans);
    return 0;
}

/** The join's own evidence: coverage, the failed checks per core, the clocks. */
static void tl_check_table(FILE *f, const pn_tt_tl_join *join, const pn_tt_tl_core *cores)
{
    size_t c;
    unsigned p;

    fprintf(f, "\nCLOCKS: %s alignment; skew estimate max %.2f us over %u anchored cores "
               "(raw core clock offset minus the host's arm-write spacing)\n",
            join->broadcast_aligned ? "BROADCAST" : "RAW", join->skew_max_us,
            (unsigned)join->anchored_cores);
    if (join->delay_rescued)
        fprintf(f, "CONTROL record taken from the header slot (%u): the stream had no room\n",
                (unsigned)join->delay_rescued);
    fprintf(f, "CORES: %zu read; failing or overflowing cores below (x,y proc: present armed "
               "count/expected recorded hash breaks unjoined skew_us)\n", join->core_count);
    for (c = 0; c < join->core_count; c++) {
        const pn_tt_tl_core_check *k = &join->checks[c];
        bool overflow = k->count[0] > k->recorded[0] || k->count[1] > k->recorded[1];

        if (k->uninstrumented) {
            fprintf(f, "  (%u,%u) UNINSTRUMENTED (family has no timeline build; %u descriptors "
                       "not timed)\n", (unsigned)cores[c].x, (unsigned)cores[c].y,
                    (unsigned)k->expected);
            continue;
        }
        if (k->unread) {
            fprintf(f, "  (%u,%u) UNREAD: the header read FAILED (%u descriptors) RED\n",
                    (unsigned)cores[c].x, (unsigned)cores[c].y, (unsigned)k->expected);
            continue;
        }
        if (k->missing_image) {
            fprintf(f, "  (%u,%u) NO IMAGE: header read, no timeline magic, but its family is "
                       "in the timeline set (%u descriptors) RED\n", (unsigned)cores[c].x,
                    (unsigned)cores[c].y, (unsigned)k->expected);
            continue;
        }
        if (k->red == 0u && !overflow && cores[c].read_ok)
            continue;
        for (p = 0; p < PN_TT_TL_PROCESSORS; p++)
            fprintf(f, "  (%u,%u) %s: %d %d %u/%u %u %s %u %u %.2f%s\n", (unsigned)cores[c].x,
                    (unsigned)cores[c].y, p ? "ncrisc" : "brisc", k->present[p], k->armed[p],
                    (unsigned)k->count[p], (unsigned)k->expected, (unsigned)k->recorded[p],
                    k->hash_ok[p] ? "ok" : "BAD", (unsigned)k->breaks[p],
                    (unsigned)k->unjoined[p], k->skew_us,
                    cores[c].stream_bad[p] ? " STREAM-BAD" : "");
    }
}

int pn_tt_tl_report_write(const pn_tt_tl_op *ops, size_t op_count, const pn_tt_tl_join *join,
                          const pn_tt_tl_core *cores, const pn_tt_tl_report_config *config,
                          FILE *tsv, FILE *summary)
{
    pn_tt_tl_instance *instances = NULL;
    pn_tt_tl_intervals *ivs = NULL;
    uint32_t *instance_of = NULL;
    size_t count;
    uint32_t units = 0u;
    size_t i;
    int rc = 0;

    if (!ops || !join || !config || config->ticks_per_second <= 0.0 ||
        join->row_count != op_count || (join->core_count && !cores))
        return -1;
    count = pn_tt_tl_instances(ops, op_count, join, config->ticks_per_second, &instances,
                               &instance_of);
    if (op_count && count == 0u)
        return -1;
    for (i = 0; i < op_count; i++)
        if (ops[i].unit + 1u > units)
            units = ops[i].unit + 1u;
    if (tsv)
        tl_write_tsv(tsv, ops, op_count, join, instances, instance_of, config->ticks_per_second);
    ivs = calloc(op_count ? op_count : 1u, sizeof(*ivs));
    if (!ivs) {
        free(instances);
        free(instance_of);
        return -1;
    }
    for (i = 0; i < op_count; i++)
        ivs[i] = pn_tt_tl_intervals_of(&join->rows[i], config->ticks_per_second);
    if (summary) {
        pn_tt_tl_control control = pn_tt_tl_control_check(
            ops, op_count, join, config->ticks_per_second, config->control_host_seconds);

        fprintf(summary, "pn_tt: TIMELINE %u unit(s), %zu descriptors (%u without a record: %u "
                         "past the stream, %u on %u uninstrumented core(s)), %zu op instances, "
                         "%zu cores; RED %u%s\n",
                (unsigned)units, op_count, (unsigned)join->ops_without_record,
                (unsigned)join->overflow, (unsigned)join->uninstrumented_ops,
                (unsigned)join->uninstrumented_cores, count, join->core_count,
                (unsigned)join->red,
                join->red ? "  <-- the join is NOT trustworthy; see CORES" : "");
        fprintf(summary, "clock %.4g ticks/s assumed\n", config->ticks_per_second);
        if (tl_unit_table(summary, ops, instances, count, units ? units : 1u) != 0 ||
            tl_family_table(summary, ops, op_count, ivs, instances, count,
                            units ? units : 1u) != 0 ||
            tl_op_table(summary, ops, op_count, ivs, instances, count, instance_of) != 0)
            rc = -1;
        if (config->control_host_seconds > 0.0 || control.found)
            fprintf(summary, "\nCONTROL (DELAY on a matmul member): requested %.2f us, card %.2f "
                             "us [%s], host wall %.2f us [%s]%s\n",
                    control.requested_us, control.card_us, control.card_ok ? "ok" : "RED",
                    control.host_us, control.host_ok ? "ok" : "RED",
                    control.found ? "" : "  (no control record joined: RED)");
        tl_check_table(summary, join, cores);
    }
    free(ivs);
    free(instances);
    free(instance_of);
    return rc;
}
