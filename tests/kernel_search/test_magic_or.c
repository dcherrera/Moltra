/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* test_magic_or — the kernel search's "magic exponent OR hoisted" rewrite is bit-exact.
 *
 * The k-quant decodes build 0x4B000000 | (w & m) per element, m a field mask (nibble 0xF<<p,
 * Q5_K bit 1<<p, Q6_K pair 3<<p, the 6-bit 0x3F<<p) below bit 24. The rewrite ORs the exponent
 * into the word once (we = w | 0x4B000000) and per element computes we & (0x4B000000 | m).
 * Checks every mask/position the kernels use on 2^24 random words plus edge words, and that a
 * planted wrong form (the exponent left out of the per-element mask) is caught. The identity
 * is the distributive law (w | E) & (m | E) = (w & m) | E, so it holds for any mask. Exit 0 = pass.
 *   cc -O2 -o build/ks/test_magic_or tests/kernel_search/test_magic_or.c && build/ks/test_magic_or */
#include <stdint.h>
#include <stdio.h>

static uint32_t rng = 2463534242u;
static uint32_t next(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

static long check_form(uint32_t m, long n, int wrong)
{
    const uint32_t E = 0x4B000000u;
    long bad = 0;
    const uint32_t edge[] = { 0, 0xFFFFFFFFu, E, ~E, 0x80000000u, 0x00FFFFFFu, 0xFF000000u };
    for (unsigned k = 0; k < sizeof(edge) / sizeof(edge[0]); k++)
        bad += (E | (edge[k] & m)) != ((edge[k] | E) & (wrong ? m : (E | m)));
    for (long i = 0; i < n; i++) {
        uint32_t w = next();
        bad += (E | (w & m)) != ((w | E) & (wrong ? m : (E | m)));
    }
    return bad;
}

static long check(uint32_t m, long n) { return check_form(m, n, 0); }

int main(void)
{
    long bad = 0, n = 1L << 24;
    for (int p = 0; p <= 16; p += 4) bad += check(0xFu << p, n);   /* nibbles (Q3_K..Q6_K) */
    for (int p = 0; p <= 7; p++)     bad += check(1u << p, n / 8);  /* Q5_K high bit */
    for (int p = 0; p <= 14; p += 2) bad += check(3u << p, n / 8);  /* Q6_K high pair */
    for (int p = 0; p <= 12; p += 4) bad += check(0x3Fu << p, n / 8);  /* combined 6-bit */
    long red = check_form(0xFu << 4, 1 << 16, 1);   /* planted: exponent left out of the mask */
    printf("magic OR hoist: %ld mismatches over the used masks; planted overlap: %ld\n", bad, red);
    if (bad || !red) {
        printf("test_magic_or: FAIL\n");
        return 1;
    }
    printf("test_magic_or: PASS\n");
    return 0;
}
