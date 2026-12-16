/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Inkling 2 Mini on p150, plan 3.3: the CPU oracle reads the FTTW artifact. The forward over the release-exact GGUF
 * (foundry ft_tt_release_gguf) and the forward over its metadata GGUF + the artifact (PN_FTTW_ORACLE; NVFP4_IN, MXFP8
 * and BF16 tiles, the experts' T from the artifact) must give BYTE-IDENTICAL logits at every position.
 *
 *   inkling2_release_gate                                    the tiny model, end to end under build/inkling2_release:
 *                                                            release + template written, converted, verified, gated
 *   inkling2_release_gate REL.gguf META.gguf ART.fttw [N [THREADS]]   the real model, N tokens (default 8)
 *
 * RED, in the same run: one scale byte S + 1 (tile 0 of the first expert layer 0's router picks, in a private
 * copy-on-write page of the artifact mapping) must make the logits DIFFER. With PN_TILED_RED=1 the artifact's decode
 * itself is off (S + 1 / x2 on each column's first tile), the identity must FAIL and the program exits 1.
 * Exit 0 only when identical, finite, not constant, and the red differs. The tiny run first checks the shared value
 * decoders (pn_nvfp4_value / pn_mxfp8_value, the tiled column decode) against the format definitions, so an identity
 * of two equally wrong decodes cannot pass.
 */
#include <execinfo.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../src/core/qweight.h"
#include "../src/models/inkling2.h"
#include "inkling2_release_tiny.h"
#include "inkling2_tiny.h"
#include "../src/formats/gguf_dequant.h"
#include "../src/formats/gguf_tiled.h"
#include "tt/convert/ft_mxfp8.h"
#include "tt/convert/ft_nvfp4.h"
#include "tt/convert/ft_tt_release_convert.h"
#include "tt/convert/ft_tt_release_gguf.h"

#ifdef USE_THREADS
#include "threadpool/threadpool.h"
#endif

#define DIR "build/inkling2_release"
#define MAX_TOKENS 64

static const int TOKENS[MAX_TOKENS] = {1,   17,  300, 42,  5,   99,  250, 7,   511, 128, 64,  3,   200, 33,  77,  401,
                                       12,  13,  14,  15,  16,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,
                                       29,  30,  31,  32,  34,  35,  36,  37,  38,  39,  40,  41,  43,  44,  45,  46,
                                       47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62};

/** The forward over `n` tokens from a fresh state; logits [n][vocab]. NULL on failure. */
static float *run(const pn_ik_model *m, int n) {
    const int vocab = m->hp.vocab;
    float *logits = malloc((size_t)n * (size_t)vocab * sizeof(float));
    pn_ik_state *s = pn_ik_state_new(m, n + 1);
    int failed = !logits || !s;

    for (int t = 0; !failed && t < n; t++)
        failed = pn_ik_step(m, s, TOKENS[t], logits + (size_t)t * (size_t)vocab) != 0;
    pn_ik_state_free(s);
    if (failed) {
        free(logits);
        return NULL;
    }
    return logits;
}

static uint64_t fnv64(const void *bytes, size_t n) {
    const unsigned char *p = bytes;
    uint64_t h = 0xcbf29ce484222325ull;

    for (size_t i = 0; i < n; i++)
        h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

/** Finite and not constant: an identity of NaNs or of a flat row proves nothing. */
static int informative(const float *v, size_t n) {
    float lo = v[0], hi = v[0];

    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i]))
            return 0;
        lo = v[i] < lo ? v[i] : lo;
        hi = v[i] > hi ? v[i] : hi;
    }
    return hi > lo;
}

static double max_abs_diff(const float *a, const float *b, size_t n) {
    double d = 0.0;

    for (size_t i = 0; i < n; i++)
        d = fabs((double)a[i] - (double)b[i]) > d ? fabs((double)a[i] - (double)b[i]) : d;
    return d;
}

/* The dispatch observer: the first NVFP4_IN expert weight a forward touches (layer 0's first routed expert). */
static const void *g_first_nvfp4;

static void observe(const pn_qweight *w, pn_qweight_op op, void *user) {
    (void)op;
    (void)user;
    if (!g_first_nvfp4 && w->type == PN_QUANT_TILED_NVFP4_IN)
        g_first_nvfp4 = w->data;
}

/** The red: S + 1 on that expert's tile 0, face row 0 (a COW page of the private mapping), rerun, restore. */
static int red_differs(const pn_ik_model *m, int n, const float *ref) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE), count = (size_t)n * (size_t)m->hp.vocab;
    unsigned char *byte;
    float *red;
    int differs;

    pn_qweight_set_dispatch_observer(observe, NULL);
    free(run(m, 1));
    pn_qweight_set_dispatch_observer(NULL, NULL);
    if (!g_first_nvfp4)
        return fprintf(stderr, "red: no NVFP4_IN expert was dispatched\n"), 0;
    byte = (unsigned char *)(uintptr_t)g_first_nvfp4;
    if (mprotect((void *)((uintptr_t)byte / page * page), page, PROT_READ | PROT_WRITE) != 0)
        return perror("red: mprotect"), 0;
    *byte = (unsigned char)(*byte + 1u);
    red = run(m, n);
    *byte = (unsigned char)(*byte - 1u);
    differs = red && memcmp(red, ref, count * sizeof(float)) != 0;
    printf("red (S + 1, one tile of one routed expert): logits %s, max |d| %.3g\n", differs ? "DIFFER" : "IDENTICAL",
           red ? max_abs_diff(red, ref, count) : -1.0);
    free(red);
    return differs;
}

static int gate(const char *rel, const char *meta, const char *fttw, int n) {
    pn_ik_model *a, *b;
    float *la = NULL, *lb = NULL;
    size_t count;
    int same, ok;

    unsetenv("PN_FTTW_ORACLE");
    a = pn_ik_model_load(rel);
    la = a ? run(a, n) : NULL;
    count = a ? (size_t)n * (size_t)a->hp.vocab : 0;
    pn_ik_model_free(a);
    setenv("PN_FTTW_ORACLE", fttw, 1);
    b = pn_ik_model_load(meta);
    unsetenv("PN_FTTW_ORACLE");
    lb = b ? run(b, n) : NULL;
    if (!la || !lb) {
        fprintf(stderr, "gate: a forward failed (release %s, artifact %s)\n", la ? "ok" : "FAILED", lb ? "ok" : "FAILED");
        return 1;
    }
    same = memcmp(la, lb, count * sizeof(float)) == 0;
    printf("release GGUF  logits fnv64 %016llx\nmeta+artifact logits fnv64 %016llx\n",
           (unsigned long long)fnv64(la, count * sizeof(float)), (unsigned long long)fnv64(lb, count * sizeof(float)));
    printf("identity over %d tokens x %zu: %s (max |d| %.3g); informative %s\n", n, count / (size_t)n,
           same ? "BYTE-IDENTICAL" : "DIFFER", max_abs_diff(la, lb, count), informative(la, count) ? "yes" : "NO");
    ok = same && informative(la, count) && red_differs(b, n, la);
    pn_ik_model_free(b);
    free(la);
    free(lb);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/** fp32 bits of a definition value (double, exact), the sign of a zero from `negative`. */
static uint32_t def_bits(double v, int negative) {
    float f = (float)v;
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return v == 0.0 ? (negative ? 0x80000000u : 0u) : b;
}

static double def_e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    const double mag = e ? ldexp(1.0 + m / 8.0, (int)e - 7) : ldexp((double)m, -9);

    return (b & 0x80u) ? -mag : mag;
}

static double def_e2m1(unsigned c) {
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};

    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}

static uint32_t f_bits(float f) {
    uint32_t b;

    memcpy(&b, &f, sizeof(b));
    return b;
}

/** Every NVFP4 (code, scale) and MXFP8 (byte, scale) value, and one tile column of each, vs the definition. */
static int check_values(void) {
    enum { COLS = 64 };
    static unsigned char nv[(COLS / 32) * FT_NVFP4_TILE_BYTES], mx_data[(COLS / 32) * 1024], mx_scale[(COLS / 32) * 32];
    static unsigned char mx_col[(COLS / 32) * 1056];
    uint8_t codes[32 * COLS / 2], scales[32 * COLS / 16], values[32 * COLS], mx_s[32 * COLS / 32];
    float panel[32 * COLS], scratch[32 * COLS];
    long bad = 0, n = 0;

    for (unsigned c = 0; c < 16; c++)
        for (unsigned sc = 0; sc < 0x7f; sc++, n++)
            bad += f_bits(pn_nvfp4_value(c, sc)) != def_bits(def_e2m1(c) * def_e4m3(sc), (c & 8u) != 0);
    for (unsigned b = 0; b < 256; b++)
        for (unsigned k = 100; k < 141 && (b & 0x7fu) != 0x7fu; k++, n++)
            bad += f_bits(pn_mxfp8_value(b, k)) != def_bits(ldexp(def_e4m3(b), (int)k - 127), (b & 0x80u) != 0);
    printf("values: %ld NVFP4 + MXFP8 values vs the definition, %ld differ\n", n, bad);
    for (size_t i = 0; i < sizeof codes; i++)
        codes[i] = (uint8_t)(i * 37u + 11u);
    for (size_t i = 0; i < sizeof scales; i++)
        scales[i] = (uint8_t)(0x30u + i % 40u);
    for (size_t i = 0; i < sizeof values; i++)
        values[i] = (uint8_t)((i * 53u + 7u) % 0x78u | ((i & 1u) << 7));
    for (size_t i = 0; i < sizeof mx_s; i++)
        mx_s[i] = (uint8_t)(113u + i % 6u);
    if (ft_nvfp4_pack_in_tiles(codes, scales, 32, COLS, NULL, nv) != FT_NVFP4_OK ||
        ft_mxfp8_pack_in_tiles(values, mx_s, 32, COLS, NULL, mx_data, mx_scale) != FT_MXFP8_OK)
        return -1;
    memcpy(mx_col, mx_data, sizeof mx_data); /* one tile column: its data tiles, then their scales */
    memcpy(mx_col + sizeof mx_data, mx_scale, sizeof mx_scale);
    long col_bad = pn_tiled_decode_column(PN_QUANT_TILED_NVFP4_IN, nv, COLS, panel, scratch) != 0;
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < COLS; c++) {
            unsigned byte = codes[r * COLS / 2 + c / 2], code = (c & 1) ? byte >> 4 : byte & 15u;
            col_bad += f_bits(panel[r * COLS + c]) !=
                       def_bits(def_e2m1(code) * def_e4m3(scales[r * COLS / 16 + c / 16]), (code & 8u) != 0);
        }
    col_bad += pn_tiled_decode_column(PN_QUANT_TILED_MXFP8, mx_col, COLS, panel, scratch) != 0;
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < COLS; c++) {
            unsigned b = values[r * COLS + c];
            col_bad += f_bits(panel[r * COLS + c]) !=
                       def_bits(ldexp(def_e4m3(b), (int)mx_s[r * COLS / 32 + c / 32] - 127), (b & 0x80u) != 0);
        }
    printf("values: one NVFP4_IN + one MXFP8 tile column decoded, %ld differ from the definition\n", col_bad);
    return bad || col_bad ? -1 : 0;
}

/** The tiny model in the release format, converted by foundry's own tools. */
static int build_tiny(void) {
    ft_tt_release_report r;
    ft_tt_release_gguf_report g;
    uint32_t kept = 0;

    mkdir("build", 0755);
    mkdir(DIR, 0755);
    if (inkling2_release_tiny_write(DIR "/template.gguf", DIR "/release.safetensors") != 0)
        return fprintf(stderr, "tiny: write failed\n"), -1;
    if (ft_tt_release_convert(DIR "/release.safetensors", IK_N_LAYER, DIR "/release.fttw", &r) != FT_TT_RELEASE_OK ||
        ft_tt_release_verify(DIR "/release.safetensors", IK_N_LAYER, DIR "/release.fttw", &r) != FT_TT_RELEASE_OK ||
        r.value_mismatches || r.t_mismatches)
        return fprintf(stderr, "tiny: FTTW convert / verify failed\n"), -1;
    printf("tiny FTTW: %u entries (%u NVFP4, %u MXFP8, %u BF16), %llu values verified\n", r.entries, r.nvfp4_tensors,
           r.mxfp8_tensors, r.bf16_tensors, (unsigned long long)r.values_checked);
    if (ft_tt_release_gguf(DIR "/release.safetensors", IK_N_LAYER, DIR "/template.gguf", DIR "/release.gguf", &g) !=
            FT_TT_RELEASE_OK ||
        g.check_mismatches || !g.checked)
        return fprintf(stderr, "tiny: release GGUF failed (twin mismatches %u of %u)\n", g.check_mismatches, g.checked),
               -1;
    printf("tiny release GGUF: %u tensors, %u from the release, %u from the template, %u twins checked equal\n",
           g.tensors, g.from_release, g.from_template, g.checked);
    if (ft_tt_release_meta_gguf(DIR "/release.gguf", DIR "/release.fttw", DIR "/release.meta.gguf", &kept) !=
        FT_TT_RELEASE_OK)
        return fprintf(stderr, "tiny: meta GGUF failed\n"), -1;
    printf("tiny meta GGUF: %u tensors\n", kept);
    return 0;
}

/* A crash on the real model prints its stack (addresses; the job script resolves them with addr2line). */
static void on_crash(int sig) {
    void *frames[64];
    int n = backtrace(frames, 64);

    fprintf(stderr, "inkling2_release_gate: signal %d, backtrace:\n", sig);
    backtrace_symbols_fd(frames, n, 2);
    _exit(128 + sig);
}

int main(int argc, char **argv) {
    int n = argc > 4 ? atoi(argv[4]) : 8;

    signal(SIGSEGV, on_crash);
    signal(SIGBUS, on_crash);

    if (argc != 1 && argc < 4) {
        fprintf(stderr, "usage: inkling2_release_gate | inkling2_release_gate REL.gguf META.gguf ART.fttw [N [THREADS]]\n");
        return 2;
    }
    if (n < 1 || n > MAX_TOKENS)
        n = 8;
#ifdef USE_THREADS
    fw_pool *pool = argc > 5 && atoi(argv[5]) > 1 ? fw_pool_new(atoi(argv[5])) : NULL;
    pn_qmv_set_pool(pool);
#endif
    if (argc == 1)
        return check_values() == 0 && build_tiny() == 0 ? gate(DIR "/release.gguf", DIR "/release.meta.gguf", DIR "/release.fttw", 16) : 1;
    return gate(argv[1], argv[2], argv[3], n);
}
