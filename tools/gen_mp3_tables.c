/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   gen_mp3_tables.c
 * @brief  Generates src/audio/mp3_tables.c: the ISO/IEC 11172-3 Layer III Huffman code tables
 *         (big values 1-31, count1 A/B) and the polyphase synthesis window D[512], recovered from
 *         an independent decoder, minimp3 (CC0, github.com/lieff/minimp3; not vendored: pass
 *         the directory holding minimp3.h).
 *
 * Huffman codes: minimp3 stores each table as a multi-level lookup array; this tool parses those
 * arrays from the header text and walks every bit pattern through the same lookup rule, which
 * yields each (x, y) symbol's code and length (checked prefix-free and complete). Window: an
 * impulse in subband k at slot 0 makes the synthesis emit D[n] * cos((16 + n % 64)(2k + 1) pi/64)
 * for n < 512 (11172-3 Fig. A.2); dividing out the cosine (taking the k with the largest |cos|)
 * gives D[n], which must land on multiples of 2^-16 (the standard's table). Taps n % 64 == 16
 * multiply cos = 0 for every k: the synthesis never uses them, so they are emitted as 0.
 *
 * Build: cc -O2 -I<minimp3 dir> tools/gen_mp3_tables.c -o build/gen_mp3_tables -lm
 * Run:   build/gen_mp3_tables <minimp3 dir>/minimp3.h > src/audio/mp3_tables.c
 *
 * @status None
 * @issues None
 * @todo   None
 */
#define MINIMP3_IMPLEMENTATION
#define MINIMP3_FLOAT_OUTPUT
#define MINIMP3_NO_SIMD
#include "minimp3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ARRAY 4096

static char *read_text(const char *path)
{
    FILE *fp = fopen(path, "rb");
    char *text;
    long len;

    if (!fp)
        return NULL;
    fseek(fp, 0, SEEK_END);
    len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    text = malloc((size_t)len + 1);
    if (text && fread(text, 1, (size_t)len, fp) != (size_t)len) {
        free(text);
        text = NULL;
    }
    if (text)
        text[len] = 0;
    fclose(fp);
    return text;
}

/* Integers of the initialiser that follows `marker` up to the closing "};". */
static int parse_array(const char *text, const char *marker, int *out)
{
    const char *p = strstr(text, marker), *end;
    int n = 0;

    if (!p)
        return -1;
    p = strchr(p, '{');
    end = strstr(p, "};");
    for (p++; p < end && n < MAX_ARRAY;) {
        char *next;
        long v = strtol(p, &next, 10);

        if (next == p) {
            p++;
            continue;
        }
        out[n++] = (int)v;
        p = next;
    }
    return n;
}

typedef struct {
    unsigned code;
    int len;
} hcode;

/* Decode one big-values pair from the left-aligned 32-bit window `bits` as minimp3 does. */
static void walk_pair(const int *codebook, uint32_t bits, int *x, int *y, int *len)
{
    int w = 5, used = 0, leaf = codebook[bits >> (32 - w)];

    while (leaf < 0) {
        used += w;
        bits <<= w;
        w = leaf & 7;
        leaf = codebook[(bits >> (32 - w)) - (leaf >> 3)];
    }
    used += leaf >> 8;
    *x = leaf & 15;
    *y = (leaf >> 4) & 15;
    *len = used;
}

static int build_pair_table(const int *tabs, int offset, int size, hcode *out)
{
    int seen = 0;

    for (int i = 0; i < 256; i++)
        out[i].len = 0;
    for (uint32_t pattern = 0; pattern < (1u << 20); pattern++) {
        uint32_t bits = pattern << 12;
        int x, y, len;

        walk_pair(tabs + offset, bits, &x, &y, &len);
        if (x >= size || y >= size || len < 1 || len > 20)
            return -1;
        if (out[x * 16 + y].len == 0) {
            out[x * 16 + y].len = len;
            out[x * 16 + y].code = bits >> (32 - len);
            seen++;
        } else if (out[x * 16 + y].len != len || out[x * 16 + y].code != bits >> (32 - len)) {
            return -1;
        }
    }
    return seen == size * size ? 0 : -1;
}

/* Kraft sum must be exactly 1 for a complete prefix code. */
static int kraft_complete(const hcode *t, int size)
{
    double sum = 0.0;

    for (int x = 0; x < size; x++)
        for (int y = 0; y < size; y++)
            sum += ldexp(1.0, -t[x * 16 + y].len);
    return fabs(sum - 1.0) < 1e-12;
}

static int build_count1(const int *cb, hcode *out)
{
    for (int i = 0; i < 16; i++)
        out[i].len = 0;
    for (uint32_t pattern = 0; pattern < (1u << 10); pattern++) {
        uint32_t bits = pattern << 22;
        int leaf = cb[bits >> 28], len, sym;

        if (!(leaf & 8))
            leaf = cb[(leaf >> 3) + (int)((bits << 4) >> (32 - (leaf & 3)))];
        len = leaf & 7;
        sym = ((leaf >> 7) & 1) << 3 | ((leaf >> 6) & 1) << 2 | ((leaf >> 5) & 1) << 1 | ((leaf >> 4) & 1);
        if (out[sym].len == 0) {
            out[sym].len = len;
            out[sym].code = bits >> (32 - len);
        } else if (out[sym].len != len || out[sym].code != bits >> (32 - len)) {
            return -1;
        }
    }
    for (int i = 0; i < 16; i++)
        if (out[i].len == 0)
            return -1;
    return 0;
}

static int measure_window(int32_t *window)
{
    double d[512];
    float response[32][1152];

    for (int k = 0; k < 32; k++) {
        float qmf[15 * 64] = { 0 }, lins[18 * 64 + 15 * 64], grbuf[576];

        for (int gr = 0; gr < 2; gr++) {
            memset(grbuf, 0, sizeof(grbuf));
            if (gr == 0)
                grbuf[k * 18] = 1.0f;
            mp3d_synth_granule(qmf, grbuf, 18, 1, response[k] + 576 * gr, lins);
        }
    }
    for (int n = 0; n < 512; n++) {
        double best = 0.0;
        int best_k = 0;

        for (int k = 0; k < 32; k++) {
            double c = cos((16 + n % 64) * (2 * k + 1) * M_PI / 64.0);
            if (fabs(c) > fabs(best)) {
                best = c;
                best_k = k;
            }
        }
        d[n] = (n % 64 == 16) ? 0.0 : response[best_k][n] / best;
    }
    /* minimp3 scales the synthesis; normalise so D[256] is the standard's 1.144989014. */
    for (int n = 0; n < 512; n++) {
        double v = d[n] / d[256] * (75038.0 / 65536.0) * 65536.0;
        double r = floor(v + 0.5);

        if (fabs(v - r) > 0.02 + 2e-6 * fabs(v)) { /* float32 synthesis rounding */
            fprintf(stderr, "window tap %d is not a multiple of 2^-16 (%.4f)\n", n, v);
            return -1;
        }
        window[n] = (int32_t)r;
    }
    return 0;
}

static void emit_pair_table(const char *name, const hcode *t, int size)
{
    printf("static const uint32_t %s[%d] = {", name, size * size);
    for (int x = 0, i = 0; x < size; x++) {
        for (int y = 0; y < size; y++, i++)
            printf("%s0x%x", i == 0 ? "\n    " : (i % 10 == 0 ? ",\n    " : ", "), (t[x * 16 + y].code << 5) | (unsigned)t[x * 16 + y].len);
    }
    printf(",\n};\n\n");
}

int main(int argc, char **argv)
{
    static int tabs[MAX_ARRAY], tab32[64], tab33[64], tabindex[64];
    static hcode pairs[32][256], count1[2][16];
    static const int sizes[32] = { 0, 2, 3, 3, 0, 4, 4, 6, 6, 6, 8, 8, 8, 16, 0, 16,
                                   16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16 };
    int32_t window[512];
    char *text;

    if (argc != 2 || !(text = read_text(argv[1]))) {
        fprintf(stderr, "usage: %s <path to minimp3.h>\n", argv[0]);
        return 2;
    }
    if (parse_array(text, "static const int16_t tabs[]", tabs) < 1000 ||
        parse_array(text, "static const uint8_t tab32[]", tab32) != 28 ||
        parse_array(text, "static const uint8_t tab33[]", tab33) != 16 ||
        parse_array(text, "static const int16_t tabindex[2*16]", tabindex) != 32) {
        fprintf(stderr, "could not parse the Huffman arrays\n");
        return 1;
    }
    for (int t = 1; t < 32; t++) {
        if (!sizes[t] || (t > 16 && t < 24) || t > 24)
            continue;
        if (build_pair_table(tabs, tabindex[t], sizes[t], pairs[t]) != 0 ||
            !kraft_complete(pairs[t], sizes[t])) {
            fprintf(stderr, "table %d: not a complete prefix code\n", t);
            return 1;
        }
    }
    if (build_count1(tab32, count1[0]) != 0 || build_count1(tab33, count1[1]) != 0 ||
        measure_window(window) != 0)
        return 1;

    printf("/* SPDX-License-Identifier: AGPL-3.0-or-later */\n");
    printf("/* Copyright (C) 2026 David (Corey) Herrera */\n");
    printf("/**\n * @file   mp3_tables.c\n");
    printf(" * @brief  ISO/IEC 11172-3 Layer III tables: Huffman codes for big-value tables 1-24\n");
    printf(" *         (16-23 share table 16's codes, 25-31 share 24's) and count1 tables A / B, and the\n");
    printf(" *         polyphase synthesis window D[512] in units of 2^-16. Generated by\n");
    printf(" *         tools/gen_mp3_tables.c; do not edit by hand.\n *\n");
    printf(" * Entry format: (code << 5) | length, indexed x * size + y (count1: v<<3|w<<2|x<<1|y).\n");
    printf(" * Window taps n %% 64 == 16 are 0: the synthesis multiplies them by cos(pi/2 * odd).\n *\n");
    printf(" * @status None\n * @issues None\n * @todo   None\n */\n");
    printf("#include \"mp3_tables.h\"\n\n");
    for (int t = 1; t < 32; t++) {
        char name[32];

        if (!sizes[t] || (t > 16 && t < 24) || t > 24)
            continue;
        snprintf(name, sizeof(name), "mp3_huff_%d", t);
        emit_pair_table(name, pairs[t], sizes[t]);
    }
    printf("const pn_mp3_huff_table pn_mp3_huff[32] = {\n");
    for (int t = 0; t < 32; t++) {
        static const int linbits[32] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11, 13 };
        int src = t >= 24 ? 24 : (t >= 16 ? 16 : t);

        if (!sizes[t])
            printf("    { 0, 0, 0 },\n");
        else
            printf("    { mp3_huff_%d, %d, %d },\n", src, sizes[t], linbits[t]);
    }
    printf("};\n\n");
    for (int c = 0; c < 2; c++) {
        printf("const uint32_t pn_mp3_count1_%c[16] = {", c ? 'b' : 'a');
        for (int i = 0; i < 16; i++)
            printf("%s0x%x", i == 0 ? "\n    " : (i % 8 == 0 ? ",\n    " : ", "), (count1[c][i].code << 5) | (unsigned)count1[c][i].len);
        printf(",\n};\n\n");
    }
    printf("const int32_t pn_mp3_synth_window[512] = {");
    for (int n = 0; n < 512; n++)
        printf("%s%d", n == 0 ? "\n    " : (n % 12 == 0 ? ",\n    " : ", "), window[n]);
    printf(",\n};\n");
    free(text);
    return 0;
}
