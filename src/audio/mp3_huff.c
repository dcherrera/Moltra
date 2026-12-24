/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   mp3_huff.c
 * @brief  Layer III quantisation and Huffman coding of one granule (long blocks, no
 *         scalefactors): the global-gain search, region / table selection and the bit writer.
 *
 * Quantisation is the standard's ix = nint(|xr| * 2^(-(gg - 210)/4))^(3/4) - 0.0946); the
 * decoder reverses it as ix^(4/3) * 2^((gg - 210)/4). With no psychoacoustic model the gain is
 * the only rate control: a binary search finds the smallest gg (finest steps) whose bit cost
 * fits the granule's share of the frame. Regions: every (region0_count, region1_count) pair is
 * tried over per-scalefactor-band cost sums, each region taking its cheapest table that can
 * code its largest value.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "mp3_internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "mp3_tables.h"

#define MP3_MAX_IX 8206            /* 15 + 2^13 - 1: the largest value table 23 / 31 can code */
#define MP3_N_SFB 22
#define MP3_TABLES 32

static const int SFB_LONG[3][MP3_N_SFB + 1] = {
    { 0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342, 418, 576 },
    { 0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576 },
    { 0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448, 550, 576 },
};

const int *mp3_sfb_long(int rate_index)
{
    return SFB_LONG[rate_index];
}

static int table_max_value(int t)
{
    const pn_mp3_huff_table *h = &pn_mp3_huff[t];

    if (!h->codes)
        return -1;
    return h->linbits ? 15 + (1 << h->linbits) - 1 : h->size - 1;
}

static int pair_bits(int t, int x, int y)
{
    const pn_mp3_huff_table *h = &pn_mp3_huff[t];
    int ax = abs(x), ay = abs(y), bits;
    int cx = ax > 15 ? 15 : ax, cy = ay > 15 ? 15 : ay;

    bits = (int)(h->codes[cx * h->size + cy] & 31u) + (ax != 0) + (ay != 0);
    if (h->linbits)
        bits += (ax >= 15 ? h->linbits : 0) + (ay >= 15 ? h->linbits : 0);
    return bits;
}

static int count1_bits(const int *q, int table_b)
{
    int sym = (q[0] != 0) << 3 | (q[1] != 0) << 2 | (q[2] != 0) << 1 | (q[3] != 0);
    int signs = (q[0] != 0) + (q[1] != 0) + (q[2] != 0) + (q[3] != 0);

    return (int)((table_b ? pn_mp3_count1_b : pn_mp3_count1_a)[sym] & 31u) + signs;
}

static void quantize(const float *xr, int gg, int *ix, int *max_out)
{
    double inv_step = pow(2.0, -(gg - 210) / 4.0);
    int max = 0;

    for (int i = 0; i < MP3_GRANULE; i++) {
        double a = fabs((double)xr[i]) * inv_step;
        int q = (int)(pow(a, 0.75) + 0.4054);

        if (q > max)
            max = q;
        ix[i] = xr[i] < 0 ? -q : q;
    }
    *max_out = max;
}

/* Split into big-values pairs, count1 quadruples and the zero tail. */
static void find_regions(mp3_granule *g)
{
    int end = MP3_GRANULE, count1 = 0;

    while (end > 1 && g->ix[end - 1] == 0 && g->ix[end - 2] == 0)
        end -= 2;
    while (end >= 4 && abs(g->ix[end - 1]) <= 1 && abs(g->ix[end - 2]) <= 1 &&
           abs(g->ix[end - 3]) <= 1 && abs(g->ix[end - 4]) <= 1) {
        end -= 4;
        count1++;
    }
    g->big_values = end / 2;
    g->count1 = count1;
}

typedef struct {
    int max[MP3_N_SFB];              /* largest |ix| per band (clipped to big values) */
    int cost[MP3_N_SFB][MP3_TABLES]; /* bits of the band in table t (INT_MAX / 4 if it cannot) */
} band_costs;

static void measure_bands(const mp3_granule *g, const int *sfb, band_costs *bc)
{
    int big_end = g->big_values * 2;

    for (int j = 0; j < MP3_N_SFB; j++) {
        int lo = sfb[j] < big_end ? sfb[j] : big_end, hi = sfb[j + 1] < big_end ? sfb[j + 1] : big_end;
        int m = 0;

        for (int i = lo; i < hi; i++)
            if (abs(g->ix[i]) > m)
                m = abs(g->ix[i]);
        bc->max[j] = m;
        for (int t = 0; t < MP3_TABLES; t++) {
            int c = 0;

            if (t == 0 || table_max_value(t) < m) {
                bc->cost[j][t] = (t == 0 && m == 0) ? 0 : INT_MAX / 4;
                continue;
            }
            for (int i = lo; i < hi; i += 2)
                c += pair_bits(t, g->ix[i], g->ix[i + 1]);
            bc->cost[j][t] = c;
        }
    }
}

/* Cheapest table for bands [ja, jb); writes the table and returns its cost. */
static int region_best(const band_costs *bc, int ja, int jb, int *table)
{
    int best = INT_MAX, best_t = 0, m = 0;

    for (int j = ja; j < jb; j++)
        if (bc->max[j] > m)
            m = bc->max[j];
    if (m == 0) {
        *table = 0;
        return 0;
    }
    for (int t = 1; t < MP3_TABLES; t++) {
        int c = 0;

        if (table_max_value(t) < m)
            continue;
        for (int j = ja; j < jb; j++)
            c += bc->cost[j][t];
        if (c < best) {
            best = c;
            best_t = t;
        }
    }
    *table = best_t;
    return best;
}

/* Band index where a region boundary at sfb index `b` falls, capped to the big-values end. */
static int band_end(const int *sfb, int b, int big_end)
{
    int j = b > MP3_N_SFB ? MP3_N_SFB : b;

    while (j > 0 && sfb[j - 1] >= big_end)
        j--;
    return j;
}

static int choose_tables(mp3_granule *g, const int *sfb)
{
    band_costs bc;
    int big_end = g->big_values * 2, best = INT_MAX;

    measure_bands(g, sfb, &bc);
    for (int r0 = 0; r0 < 16; r0++) {
        for (int r1 = 0; r1 < 8 && r0 + r1 + 2 <= MP3_N_SFB; r1++) {
            int e0 = band_end(sfb, r0 + 1, big_end), e1 = band_end(sfb, r0 + r1 + 2, big_end);
            int e2 = band_end(sfb, MP3_N_SFB, big_end), t[3], c;

            if (e1 < e0)
                e1 = e0;
            c = region_best(&bc, 0, e0, &t[0]) + region_best(&bc, e0, e1, &t[1]) +
                region_best(&bc, e1, e2, &t[2]);
            if (c < best) {
                best = c;
                g->region0_count = r0;
                g->region1_count = r1;
                memcpy(g->table_select, t, sizeof(t));
            }
        }
    }
    return best;
}

/* Total Huffman bits for the granule's current ix; sets regions, tables and count1 table. */
static int granule_cost(mp3_granule *g, int rate_index)
{
    int big = choose_tables(g, mp3_sfb_long(rate_index)), a = 0, b = 0;
    int start = g->big_values * 2;

    for (int q = 0; q < g->count1; q++) {
        a += count1_bits(g->ix + start + 4 * q, 0);
        b += count1_bits(g->ix + start + 4 * q, 1);
    }
    g->count1_table = b < a;
    return big + (b < a ? b : a);
}

void mp3_quantize_granule(const float *xr, int rate_index, int max_bits, mp3_granule *g)
{
    int lo = 0, hi = 255, best = -1;

    memset(g, 0, sizeof(*g));
    while (lo <= hi) {
        int mid = (lo + hi) / 2, max, bits;

        quantize(xr, mid, g->ix, &max);
        if (max > MP3_MAX_IX) {
            lo = mid + 1;
            continue;
        }
        find_regions(g);
        bits = granule_cost(g, rate_index);
        if (bits <= max_bits && bits < 4096) {
            best = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if (best < 0) {
        memset(g, 0, sizeof(*g));
        g->global_gain = 210;
        return;
    }
    quantize(xr, best, g->ix, &lo);
    find_regions(g);
    g->part2_3_length = granule_cost(g, rate_index);
    g->global_gain = best;
}

static void write_value_tail(mp3_bits *w, int v, int linbits)
{
    int a = abs(v);

    if (linbits && a >= 15)
        mp3_put(w, (uint32_t)(a - 15), linbits);
    if (a)
        mp3_put(w, v < 0, 1);
}

void mp3_write_huffman(mp3_bits *w, const mp3_granule *g, int rate_index)
{
    const int *sfb = mp3_sfb_long(rate_index);
    int big_end = g->big_values * 2;
    int r0_end = sfb[g->region0_count + 1];
    int r1_idx = g->region0_count + g->region1_count + 2;
    int r1_end = sfb[r1_idx > MP3_N_SFB ? MP3_N_SFB : r1_idx];
    const uint32_t *c1 = g->count1_table ? pn_mp3_count1_b : pn_mp3_count1_a;

    for (int i = 0; i < big_end; i += 2) {
        int t = g->table_select[i < r0_end ? 0 : (i < r1_end ? 1 : 2)];
        const pn_mp3_huff_table *h = &pn_mp3_huff[t];
        int x = g->ix[i], y = g->ix[i + 1], cx, cy;
        uint32_t e;

        if (t == 0)
            continue;
        cx = abs(x) > 15 ? 15 : abs(x);
        cy = abs(y) > 15 ? 15 : abs(y);
        e = h->codes[cx * h->size + cy];
        mp3_put(w, e >> 5, (int)(e & 31u));
        write_value_tail(w, x, h->linbits);
        write_value_tail(w, y, h->linbits);
    }
    for (int q = 0; q < g->count1; q++) {
        const int *v = g->ix + big_end + 4 * q;
        int sym = (v[0] != 0) << 3 | (v[1] != 0) << 2 | (v[2] != 0) << 1 | (v[3] != 0);

        mp3_put(w, c1[sym] >> 5, (int)(c1[sym] & 31u));
        for (int k = 0; k < 4; k++)
            if (v[k])
                mp3_put(w, v[k] < 0, 1);
    }
}
